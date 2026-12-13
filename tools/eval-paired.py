"""Ruler v2: perturbed-start evaluation with named variant sets and paired output.

The trainer's 8 variants are only four different races (a forced left at
decisions 3-4 equals the policy's own choice), weighted 3:3:1:1, and the same
four races are used both to select a checkpoint and to report it. This tool
runs larger, more diverse sets and writes one finish time per variant so two
checkpoints can be compared pair by pair on identical perturbations
(tools/eval-compare.py).

Variant sets (see python/kartrl/variants.py):
  legacy8    the trainer's historical set: steer 0/1/2 at decisions 3-4
  select18   unperturbed slot 0/1 + steer 1/2 at decision 3..6 on both slots
  holdout18  the same with decisions 7..10 (confirmation only)

A DNF is scored as 240000 ms in `scoredMs` and reported separately.

usage:
  KART_DECISION_MS=16 PYTHONPATH="$PWD/python" .venv/bin/python \
    tools/eval-paired.py runs/<run>/best.pt --set select18 --out /tmp/a.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import importlib.util

RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "python"))

_spec = importlib.util.spec_from_file_location("eval_multi", RL_ROOT / "tools" / "eval-multi.py")
eval_multi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_multi)
load_policy = eval_multi.load_policy  # noqa: E402
from kartrl import variants as variant_sets  # noqa: E402
from kartrl.pool import WorkerPool, merge_batches  # noqa: E402

DNF_MS = 240000


VARIANT_SETS = variant_sets.VARIANT_SETS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--set", default="select18", choices=sorted(VARIANT_SETS))
    parser.add_argument("--actor-hidden", type=int, default=512)
    parser.add_argument("--decision-ms", type=int, default=16)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-mask", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    variants = VARIANT_SETS[args.set]()
    episodes = len(variants)
    # The pool must hold exactly `episodes` environments: take the divisor of
    # the episode count closest to the requested worker count.
    divisors = [d for d in range(1, episodes + 1) if episodes % d == 0]
    workers = min(divisors, key=lambda d: (abs(d - args.workers), -d))
    per_worker = episodes // workers
    policy, rms, data = load_policy(args.checkpoint, args.actor_hidden)
    pool = WorkerPool(workers=workers, envs_per_worker=per_worker, seed=args.seed,
                      gauge_bonus=True, log_name="eval-paired")
    spawns = []
    for slot, pattern in variants:
        spawns.append({"kind": "start", "s": 0.0, "lane": float(slot), "speed": 0.0,
                       "nitro": 0, "instant": 0.0, "gauge": 0.0, "lap": 0,
                       "startWindow": True, "startSlot": int(slot),
                       "steer": pattern[0][1] if pattern else 0})
    batch = merge_batches([pool.reset_one(i, 3, args.seed + i, spawns[i])
                           for i in range(episodes)])
    forced = {}
    for i, (_, pattern) in enumerate(variants):
        for step, steer in pattern:
            forced.setdefault(step, []).append((i, steer))
    max_steps = int(math.ceil(288.0 * 1000.0 / args.decision_ms))
    steps = np.zeros(episodes, dtype=np.int64)
    frozen = np.zeros(episodes, dtype=bool)
    records = [None] * episodes
    started = time.time()
    try:
        for _ in range(max_steps):
            if frozen.all():
                break
            obs = rms.normalize(batch.obs)
            actions, _, _, _ = policy.act(obs, deterministic=True,
                                          mask=None if args.no_mask else batch.mask)
            for step, items in forced.items():
                for i, steer in items:
                    if not frozen[i] and int(steps[i]) == step:
                        actions[i, 0] = steer
            batch = pool.step(actions)
            steps += (~frozen).astype(np.int64)
            for i in range(episodes):
                if frozen[i] or not batch.done[i]:
                    continue
                frozen[i] = True
                records[i] = {
                    "variant": i, "slot": variants[i][0],
                    "pattern": variants[i][1],
                    "finished": bool(batch.finished[i]),
                    "finishMs": int(batch.finish_ms[i]) if batch.finished[i] else None,
                    "wallTicks": int(batch.wall_ticks[i]),
                    "failCode": int(batch.fail[i]),
                    "distance": round(float(batch.distance[i]), 1),
                    "boostUses": int(batch.boost_uses[i]),
                    "instantUses": int(batch.instant_uses[i]),
                    "gaugeWasted": round(float(batch.gauge_wasted[i]), 2),
                    "steps": int(steps[i]),
                }
    finally:
        pool.close()

    rows = []
    for i in range(episodes):
        row = records[i] or {
            "variant": i, "slot": variants[i][0], "pattern": variants[i][1],
            "finished": False, "finishMs": None, "wallTicks": 0, "failCode": -1,
            "distance": round(float(batch.distance[i]), 1), "boostUses": 0,
            "instantUses": 0, "gaugeWasted": 0.0, "steps": int(steps[i]),
        }
        row["scoredMs"] = row["finishMs"] if row["finished"] else DNF_MS
        rows.append(row)
    times = [r["finishMs"] for r in rows if r["finished"]]
    scored = [r["scoredMs"] for r in rows]
    distinct = len({r["scoredMs"] for r in rows})
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "set": args.set, "episodes": episodes, "distinctRaces": distinct,
        "finished": len(times),
        "meanMs": round(statistics.mean(scored), 1),
        "meanFinishedMs": round(statistics.mean(times), 1) if times else None,
        "medianMs": int(statistics.median(scored)),
        "bestMs": min(scored), "worstMs": max(scored),
        "sdMs": round(statistics.pstdev(scored), 1),
        "walls": sum(r["wallTicks"] for r in rows),
        "wallSeconds": round(time.time() - started, 1),
        "rows": rows,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))
    for r in rows:
        print("  " + json.dumps({k: r[k] for k in ("variant", "slot", "pattern", "finished",
                                                    "finishMs", "wallTicks", "boostUses")}))


if __name__ == "__main__":
    main()
