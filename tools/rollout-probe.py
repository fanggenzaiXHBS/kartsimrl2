"""Rollout probe: does the greedy policy leave value on the table?

At every N-th decision of the policy's own benchmark race, every single-head
alternative action is simulated ahead with the real engine (the policy itself
drives after the first decision) and the critic's value is added at the end.
The difference to the same number for the policy's own action is what a
one-step-lookahead driver would gain at that decision. The reward is progress
minus 10 per second, so 0.05 units is 5 ms.

Diagnostic only: nothing is trained, exported or changed.

usage:
  PYTHONPATH="$PWD/python" .venv/bin/python -u tools/rollout-probe.py \
    runs/relay6b-climb-20261211/best.pt --out runs/rollout-probe-6b.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "python"))

from kartrl.pool import WorkerPool, merge_batches  # noqa: E402
from kartrl.protocol import ACTION_DIMS  # noqa: E402
from kartrl.train import Trainer, parse_args  # noqa: E402

HEAD_OFFSETS = np.cumsum([0] + list(ACTION_DIMS[:-1])).tolist()
# The policy's own action plus every single-head alternative: 1 + 3 + 2 + 3.
K = 1 + sum(ACTION_DIMS) - len(ACTION_DIMS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("init")
    ap.add_argument("--out", default=str(RL_ROOT / "runs" / "rollout-probe.jsonl"))
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--offset", type=int, default=10)
    ap.add_argument("--horizons", default="16,62,125")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-steps", type=int, default=7000)
    args = ap.parse_args()
    horizons = [int(x) for x in args.horizons.split(",")]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_argv = ["--stage", "3", "--decision-ms", "16", "--time-cost-per-second", "10",
                 "--actor-hidden", "512", "--no-export", "--init", args.init]
    trainer = Trainer(parse_args(base_argv + ["--seed", str(args.seed),
                                              "--run-dir", str(out_path.parent)]))
    trainer.policy.eval()
    pool = WorkerPool(workers=1, envs_per_worker=K, seed=args.seed + 900000, gauge_bonus=False,
                      log_name="rollout-probe")
    spawn = {"kind": "start", "s": 0.0, "lane": 0.0, "speed": 0.0, "nitro": 0,
             "instant": 0.0, "gauge": 0.0, "lap": 0, "startWindow": True, "startSlot": 0}
    seed = args.seed + 900000
    batch = merge_batches([pool.reset_one(i, 3, seed, spawn) for i in range(K)])

    def rollout(first: np.ndarray):
        """Environment i takes first[i] at the first decision, then the greedy
        policy drives. Returns the reward sum and reward sum plus the critic's
        value at each horizon, and the observation after the first step."""
        cum = np.zeros(K, dtype=np.float64)
        alive = np.ones(K, dtype=bool)
        cums: dict[int, np.ndarray] = {}
        vals: dict[int, np.ndarray] = {}
        b = pool.step(first)
        first_obs = b.obs.copy()
        for t in range(1, max(horizons) + 1):
            cum += np.where(alive, b.reward, 0.0)
            alive &= ~b.done
            if t in horizons:
                obs = trainer.rms.normalize(b.obs)
                _, _, value, _ = trainer.policy.act(obs, deterministic=True, mask=b.mask)
                cums[t] = cum.copy()
                vals[t] = cum + np.where(alive, value.astype(np.float64), 0.0)
            if t == max(horizons):
                break
            obs = trainer.rms.normalize(b.obs)
            b = pool.step(trainer.policy.greedy_actions(obs, mask=b.mask))
        return cums, vals, first_obs

    t0 = time.time()
    exact = None
    probes = 0
    step = 0
    with open(out_path, "w") as out:
        while step < args.max_steps and not bool(batch.done[0]):
            obs = trainer.rms.normalize(batch.obs)
            base = trainer.policy.greedy_actions(obs, mask=batch.mask)
            if step % args.every == args.offset:
                pool.save_all(0)
                base0 = base[0].copy()
                cands = [base0]
                meta = [[-1, -1]]
                for h, size in enumerate(ACTION_DIMS):
                    for k in range(size):
                        if k != int(base0[h]) and bool(batch.mask[0, HEAD_OFFSETS[h] + k]):
                            alt = base0.copy()
                            alt[h] = k
                            cands.append(alt)
                            meta.append([h, k])
                first = np.tile(base0, (K, 1))
                for i, alt in enumerate(cands):
                    first[i] = alt
                cums, vals, first_obs = rollout(first)
                if exact is None:
                    pool.restore_all(0)
                    again = pool.step(first)
                    exact = bool(np.array_equal(again.obs, first_obs))
                    print(f"[probe] restore exact: {exact}", flush=True)
                batch = pool.restore_all(0)
                out.write(json.dumps({
                    "step": step, "distance": float(batch.distance[0]),
                    "speed": float(batch.speed[0]), "boostState": int(batch.boost_state[0]),
                    "base": [int(x) for x in base0], "meta": meta,
                    "cum": {str(h): [round(float(x), 4) for x in cums[h]] for h in horizons},
                    "val": {str(h): [round(float(x), 4) for x in vals[h]] for h in horizons},
                }) + "\n")
                probes += 1
                if probes % 25 == 0:
                    print(f"[probe] {probes} probes, step {step}, {time.time() - t0:.0f}s",
                          flush=True)
            batch = pool.step(base)
            step += 1
    pool.close()

    rows = [json.loads(line) for line in open(out_path)]
    print(f"[probe] {len(rows)} probes, {step} decisions, restore exact {exact}, "
          f"{time.time() - t0:.0f}s", flush=True)
    for key in ("val", "cum"):
        for h in horizons:
            gains, heads = [], []
            for row in rows:
                values = row[key][str(h)]
                deltas = [x - values[0] for x in values[1:]]
                if not deltas:
                    continue
                j = int(np.argmax(deltas))
                gains.append(deltas[j])
                heads.append(row["meta"][j + 1][0])
            if not gains:
                continue
            g = np.array(gains)
            label = "reward + critic" if key == "val" else "reward only"
            print(f"[probe] {label}, horizon {h} ({h * 16} ms): mean best gain "
                  f"{g.mean() * 100:.1f} ms, median {np.median(g) * 100:.1f} ms, "
                  f">5 ms: {(g > 0.05).mean():.1%}, >20 ms: {(g > 0.2).mean():.1%}, "
                  f">50 ms: {(g > 0.5).mean():.1%}, >100 ms: {(g > 1.0).mean():.1%}",
                  flush=True)
            if key == "val":
                heads = np.array(heads)
                print("          winning head (0 dir, 1 throttle, 2 drift, 3 nitro, 4 instant): "
                      + json.dumps({int(k): int((heads == k).sum()) for k in range(5)}),
                      flush=True)


if __name__ == "__main__":
    main()
