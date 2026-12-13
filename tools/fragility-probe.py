"""Matched random-perturbation control for the cost of a hill-climb segment.

Every 10-update PPO segment of the hill-climb lands 90-170 ms worse on the
8-variant mean, whatever the spawn mix or the sampling temperature (relay8b /
9a / 10a / 10b / 10c, 2026-12-11). This probe asks whether that cost comes
from the direction PPO takes or only from the size of the step: it applies
random directions in actor parameter space, scaled so that the mean
KL(pi_theta || pi_theta+delta) on the greedy policy's own states equals a
10-update segment's, and evaluates both signs on the same 8 perturbed starts
the trainer uses.

usage:
  PYTHONPATH=python .venv/bin/python tools/fragility-probe.py \
      runs/relay6b-climb-20261211/best.pt --directions 4 --kl 0.015 0.04 --seed 77
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "python"))

from kartrl.pool import WorkerPool  # noqa: E402
from kartrl.train import Trainer, parse_args  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("init")
    ap.add_argument("--directions", type=int, default=4, help="random directions per KL target")
    ap.add_argument("--kl", type=float, nargs="+", default=[0.015], help="KL targets")
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--states", type=int, default=4096)
    ap.add_argument("--run-dir", default=str(RL_ROOT / "runs" / "fragility-probe"))
    args = ap.parse_args()

    argv = ["--stage", "3", "--decision-ms", "16", "--time-cost-per-second", "10",
            "--seed", str(args.seed), "--actor-hidden", "512", "--no-export",
            "--run-dir", args.run_dir, "--init", args.init]
    trainer = Trainer(parse_args(argv))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    trainer.eval_episode_log = run_dir / "episodes-eval.jsonl"
    pool = WorkerPool(workers=2, envs_per_worker=4, seed=args.seed + 900000, gauge_bonus=False,
                      log_name="fragility", episode_log=str(trainer.eval_episode_log),
                      episode_kind="eval")
    trainer.eval_pool = pool
    trainer.policy.eval()
    out = open(run_dir / "fragility.jsonl", "a")

    def emit(row: dict) -> None:
        row["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(json.dumps(row), flush=True)

    # Greedy states of the unperturbed policy (one race from the start line).
    batch = pool.reset_all(mode=1, seed=args.seed + 500000)
    states = []
    for _ in range(args.states):
        obs = trainer.rms.normalize(batch.obs)
        states.append(obs[0].copy())
        actions, _, _, _ = trainer.policy.act(obs, deterministic=True, mask=batch.mask)
        batch = pool.step(actions)
        if batch.done[0]:
            break
    obs_t = torch.as_tensor(np.stack(states), dtype=torch.float32)
    print(f"[probe] {len(states)} greedy states", flush=True)

    actor = trainer.policy.actor
    params = [p for p in actor.parameters()]
    backup = [p.detach().clone() for p in params]

    def probs(idx: torch.Tensor) -> list[torch.Tensor]:
        with torch.no_grad():
            return [torch.softmax(logit, dim=-1) for logit in actor(obs_t[idx])]

    def kl(p1: list[torch.Tensor], p2: list[torch.Tensor]) -> float:
        return float(sum((a * (a.clamp_min(1e-12).log() - b.clamp_min(1e-12).log())).sum(-1).mean()
                         for a, b in zip(p1, p2)))

    all_idx = torch.arange(obs_t.shape[0])
    sub_idx = all_idx[:: max(1, obs_t.shape[0] // 512)]
    base_all = probs(all_idx)
    base_sub = probs(sub_idx)

    def measure(direction, scale) -> float:
        with torch.no_grad():
            for p, d, b in zip(params, direction, backup):
                p.copy_(b).add_(d, alpha=scale)
        value = kl(base_sub, probs(sub_idx))
        with torch.no_grad():
            for p, b in zip(params, backup):
                p.copy_(b)
        return value

    def scale_for(direction, target: float) -> tuple[float, float]:
        # KL is quadratic in the scale for small steps: one probe, two Newton steps.
        probe = 1e-3
        k = max(measure(direction, probe), 1e-12) / (probe * probe)
        scale = float(np.sqrt(target / k))
        for _ in range(3):
            got = measure(direction, scale)
            if got <= 1e-9:
                break
            scale *= float(np.sqrt(target / got))
        return scale, measure(direction, scale)

    def evaluate() -> dict:
        result = trainer.evaluate()
        return {"meanMs": float(result["meanMs"]), "walls": int(result["wallTicks"]),
                "benchmarkMs": result.get("benchmarkMs")}

    try:
        # How close the greedy decisions are to flipping: a small top-2 logit
        # gap is what turns a tiny weight change into a different trajectory.
        with torch.no_grad():
            logits = actor(obs_t)
        ties = {}
        for h, logit in enumerate(logits):
            top2 = logit.topk(2, dim=-1).values
            gap = top2[:, 0] - top2[:, 1]
            ties[f"head{h}"] = {"medianGap": round(float(gap.median()), 4),
                                "frac<0.05": round(float((gap < 0.05).float().mean()), 4),
                                "frac<0.2": round(float((gap < 0.2).float().mean()), 4)}
        emit({"kind": "ties", **ties})
        emit({"kind": "baseline", **evaluate()})
        seed = args.seed * 1000
        for target in args.kl:
            for _ in range(args.directions):
                seed += 1
                gen = torch.Generator().manual_seed(seed)
                direction = [torch.randn(p.shape, generator=gen) for p in params]
                scale, kl_sub = scale_for(direction, target)
                with torch.no_grad():
                    for p, d, b in zip(params, direction, backup):
                        p.copy_(b).add_(d, alpha=scale)
                kl_full = kl(base_all, probs(all_idx))
                plus = evaluate()
                with torch.no_grad():
                    for p, d, b in zip(params, direction, backup):
                        p.copy_(b).add_(d, alpha=-scale)
                minus = evaluate()
                with torch.no_grad():
                    for p, b in zip(params, backup):
                        p.copy_(b)
                emit({"kind": "random", "seed": seed, "klTarget": target, "scale": scale,
                      "kl": kl_full, "plus": plus, "minus": minus})
    finally:
        with torch.no_grad():
            for p, b in zip(params, backup):
                p.copy_(b)
        pool.close()


if __name__ == "__main__":
    main()
