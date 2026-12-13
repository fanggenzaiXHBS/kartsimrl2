"""Gate 3: measure (worker processes x envs, torch threads/device) throughput.

The winner is the fastest full training loop (rollout + PPO update) whose
estimated peak memory stays below 70% of physical RAM.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .model import ActorCritic, RunningMeanStd
from .pool import WorkerPool
from .ppo import PPOConfig, RolloutBuffer, ppo_update
from .protocol import OBS_DIM

RL_ROOT = Path(__file__).resolve().parents[2]


def probe_mps() -> bool:
    """MPS can terminate the process on some torch builds; probe in a child."""
    import subprocess
    import sys
    code = ("import torch; x=torch.randn(64,88); m=torch.nn.Linear(88,256); "
            "y=m(x.to('mps')); torch.nn.functional.silu(y).sum().item()")
    try:
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=120)
        return result.returncode == 0
    except Exception:
        return False


def rss_bytes(kind):
    value = resource.getrusage(kind).ru_maxrss
    return int(value)  # macOS reports bytes


def total_ram_bytes():
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        return 8 * 1024 ** 3


def run_combo(workers, envs_per_worker, threads, device, rollout=128, updates=8,
              warmup=2, seed=5):
    torch.set_num_threads(max(1, threads))
    gauge_bonus = True
    pool = WorkerPool(workers=workers, envs_per_worker=envs_per_worker, seed=seed,
                      gauge_bonus=gauge_bonus, log_name="bench")
    n_envs = pool.n_envs
    policy = ActorCritic(OBS_DIM, 256, device=device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
    rms = RunningMeanStd(OBS_DIM)
    buffer = RolloutBuffer(rollout, n_envs)
    ppo = PPOConfig(epochs=4, minibatch_size=min(256, max(32, rollout * n_envs // 2)))
    rng = np.random.default_rng(seed)
    batch = pool.reset_all(mode=0, seed=seed)
    obs = batch.obs
    total_steps = 0
    start = time.time()
    rollout_time = 0.0
    update_time = 0.0
    try:
        for it in range(warmup + updates):
            t0 = time.time()
            for t in range(rollout):
                norm = rms.normalize(obs)
                actions, logp_heads, values = policy.act_heads(norm, mask=batch.mask)
                buffer.obs[t] = norm
                buffer.raw_obs[t] = obs
                buffer.actions[t] = actions
                buffer.logp_heads[t] = logp_heads
                buffer.values[t] = values
                buffer.masks[t] = batch.mask
                batch = pool.step(actions)
                buffer.rewards[t] = batch.reward
                buffer.dones[t] = batch.done.astype(np.float32)
                obs = batch.obs
                total_steps += n_envs
            t1 = time.time()
            norm_last = rms.normalize(obs)
            with torch.no_grad():
                last_value = policy.critic(torch.as_tensor(
                    norm_last, dtype=torch.float32, device=policy.device)).cpu().numpy()
            adv, ret = buffer.compute_gae(last_value, 0.995, 0.95)
            ppo_update(policy, optimizer, buffer, adv, ret, ppo, rng)
            t2 = time.time()
            rms.update(buffer.raw_obs.reshape(-1, OBS_DIM))
            if it >= warmup:
                rollout_time += t1 - t0
                update_time += t2 - t1
        elapsed = rollout_time + update_time
        measured_steps = updates * rollout * n_envs
        fps = measured_steps / max(1e-9, elapsed)
        stats = pool.worker_stats()
        child_rss = int(stats.get("workerRss", 0))
        self_rss = rss_bytes(resource.RUSAGE_SELF)
        peak_estimate = self_rss + child_rss
        return {
            "workers": workers, "envsPerWorker": envs_per_worker, "nEnvs": n_envs,
            "threads": threads, "device": device,
            "rolloutSec": round(rollout_time, 3), "updateSec": round(update_time, 3),
            "updateShare": round(update_time / max(1e-9, elapsed), 3),
            "fps": round(fps, 1),
            "simX": round(fps * (int(os.environ.get("KART_DECISION_MS", "32")) / 1000.0), 1),
            "pythonRssMB": round(self_rss / 1048576, 1),
            "workerSumRssMB": round(child_rss / 1048576, 1),
            "peakEstimateMB": round(peak_estimate / 1048576, 1),
            "startupSec": round(pool.startup_seconds, 2),
        }
    finally:
        pool.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(RL_ROOT / "runs" / "benchmark.json"))
    parser.add_argument("--updates", type=int, default=6)
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--decision-ms", type=int, default=32)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    if args.decision_ms <= 0 or args.decision_ms % 4 != 0:
        parser.error("--decision-ms must be a positive multiple of 4")
    os.environ["KART_DECISION_MS"] = str(args.decision_ms)
    ram = total_ram_bytes()
    limit = ram * 0.70
    # MPS is disabled: torch 2.15.0 aborts the process inside Metal Linear
    # (NSInvalidArgumentException MPSNDArray arrayViewWithShape). Probing it
    # makes macOS show "Python quit unexpectedly" dialogs, so it is a fixed
    # documented exclusion instead of a runtime probe.
    mps_ok = False
    combos = [
        (1, 4, 2, "cpu"),
        (2, 3, 2, "cpu"),
        (2, 4, 2, "cpu"),
        (2, 5, 2, "cpu"),
        (3, 3, 1, "cpu"),
        (3, 4, 1, "cpu"),
        (3, 5, 1, "cpu"),
        (4, 2, 1, "cpu"),
        (4, 3, 1, "cpu"),
    ]
    print("[bench] MPS excluded (Metal Linear crash on this torch build); cpu only")
    if args.quick:
        combos = [(1, 4, 2, "cpu"), (2, 4, 2, "cpu")]
    rows = []
    print(f"[bench] total RAM {ram / 1024**3:.1f} GB, peak limit {limit / 1024**3:.1f} GB")
    for workers, envs, threads, device in combos:
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        label = f"{workers}p x {envs}e, threads={threads}, {device}"
        print(f"[bench] running {label} ...", flush=True)
        try:
            row = run_combo(workers, envs, threads, device,
                            rollout=args.rollout, updates=args.updates)
            row["withinMemory"] = row["peakEstimateMB"] * 1048576 <= limit
            print(f"[bench]   {row['fps']} fps = {row['simX']}x, update {row['updateShare'] * 100:.0f}%, "
                  f"peak ~{row['peakEstimateMB']} MB, mem ok={row['withinMemory']}", flush=True)
        except Exception as error:  # noqa: BLE001
            row = {"workers": workers, "envsPerWorker": envs, "threads": threads,
                   "device": device, "error": str(error), "fps": 0, "withinMemory": False}
            print(f"[bench]   failed: {error}", flush=True)
        rows.append(row)
        time.sleep(2)
    valid = [row for row in rows if row.get("fps") and row.get("withinMemory")]
    best = max(valid, key=lambda row: row["fps"]) if valid else None
    report = {"ramGB": ram / 1024**3, "limit70GB": limit / 1024**3,
              "decisionMs": args.decision_ms,
              "combos": rows, "best": best, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps({"best": best}, ensure_ascii=False, indent=1))
    return 0 if best else 1


if __name__ == "__main__":
    raise SystemExit(main())
