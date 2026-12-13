"""Rollout planner: drive one race with one-step lookahead on the real engine.

At every decision from --from-step on, the policy's own action and every
single-head alternative are simulated --horizon decisions ahead (the policy
drives after the first decision) and the critic's value is added at the end.
The alternative is taken only when it beats the policy's action by more than
--delta reward units (10 units are one second). With --from-step 0 the planner
drives the whole race; with a late start only its tail, which is the cheap way
to see whether its choices help or hurt.

This is an experiment, not a training run: nothing is exported and the policy
is not changed.

usage:
  PYTHONPATH="$PWD/python" .venv/bin/python -u tools/rollout-planner.py \
    runs/relay6b-climb-20261211/best.pt --out runs/rollout-planner/tail-d0.2.json \
    --from-step 5400 --horizon 62 --delta 0.2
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
    ap.add_argument("--out", default=str(RL_ROOT / "runs" / "rollout-planner" / "result.json"))
    ap.add_argument("--from-step", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=62)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-steps", type=int, default=7000)
    args = ap.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_argv = ["--stage", "3", "--decision-ms", "16", "--time-cost-per-second", "10",
                 "--actor-hidden", "512", "--no-export", "--init", args.init]
    trainer = Trainer(parse_args(base_argv + ["--seed", str(args.seed),
                                              "--run-dir", str(out_path.parent)]))
    trainer.policy.eval()
    seed = args.seed + 900000
    pool = WorkerPool(workers=1, envs_per_worker=K, seed=seed, gauge_bonus=False,
                      log_name="rollout-planner")
    spawn = {"kind": "start", "s": 0.0, "lane": float(args.slot), "speed": 0.0, "nitro": 0,
             "instant": 0.0, "gauge": 0.0, "lap": 0, "startWindow": True,
             "startSlot": int(args.slot)}
    batch = merge_batches([pool.reset_one(i, 3, seed, spawn) for i in range(K)])

    def rollout(first: np.ndarray) -> np.ndarray:
        """Reward over the horizon plus the critic's value at its end, per env."""
        cum = np.zeros(K, dtype=np.float64)
        alive = np.ones(K, dtype=bool)
        b = pool.step(first)
        for t in range(1, args.horizon + 1):
            cum += np.where(alive, b.reward, 0.0)
            alive &= ~b.done
            if t == args.horizon:
                break
            obs = trainer.rms.normalize(b.obs)
            b = pool.step(trainer.policy.greedy_actions(obs, mask=b.mask))
        obs = trainer.rms.normalize(b.obs)
        _, _, value, _ = trainer.policy.act(obs, deterministic=True, mask=b.mask)
        return cum + np.where(alive, value.astype(np.float64), 0.0)

    t0 = time.time()
    step = 0
    overrides = []
    while step < args.max_steps and not bool(batch.done[0]):
        obs = trainer.rms.normalize(batch.obs)
        base = trainer.policy.greedy_actions(obs, mask=batch.mask)
        chosen = base[0].copy()
        if step >= args.from_step:
            pool.save_all(0)
            cands = [chosen]
            meta = [(-1, -1)]
            for h, size in enumerate(ACTION_DIMS):
                for k in range(size):
                    if k != int(chosen[h]) and bool(batch.mask[0, HEAD_OFFSETS[h] + k]):
                        alt = chosen.copy()
                        alt[h] = k
                        cands.append(alt)
                        meta.append((h, k))
            first = np.tile(chosen, (K, 1))
            for i, alt in enumerate(cands):
                first[i] = alt
            vals = rollout(first)
            j = int(np.argmax(vals))
            gain = float(vals[j] - vals[0])
            if j > 0 and gain > args.delta:
                chosen = cands[j].copy()
                overrides.append({"step": step, "head": meta[j][0], "k": meta[j][1],
                                  "gain": round(gain, 4)})
            batch = pool.restore_all(0)
            if step % 100 == 0:
                print(f"[planner] step {step}, {len(overrides)} overrides, "
                      f"{time.time() - t0:.0f}s", flush=True)
        batch = pool.step(np.tile(chosen, (K, 1)))
        step += 1
    pool.close()

    finished = bool(batch.finished[0])
    result = {"finished": finished,
              "finishMs": int(batch.finish_ms[0]) if finished else None,
              "wallTicks": int(batch.wall_ticks[0]), "failCode": int(batch.fail[0]),
              "steps": step, "fromStep": args.from_step, "horizon": args.horizon,
              "delta": args.delta, "slot": args.slot, "seconds": round(time.time() - t0, 1),
              "overrides": overrides}
    out_path.write_text(json.dumps(result))
    print(f"[planner] finished={finished} finishMs={result['finishMs']} "
          f"walls={result['wallTicks']} overrides={len(overrides)} "
          f"fromStep={args.from_step} horizon={args.horizon} delta={args.delta} "
          f"({result['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
