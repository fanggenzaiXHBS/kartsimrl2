"""Multi-episode evaluation of a checkpoint (deterministic or stochastic).

One deterministic race from the official start is a single trajectory of a
chaotic drift system: a change that costs one or two decisions can swing it
by seconds. This tool runs E races in parallel and reports the distribution,
so a policy change can be judged on its mean, not on one lucky/unlucky run.

The deterministic argmax race is what counts as the record; the stochastic
races (sampling from the policy with the same mask) estimate robustness.

Default protocol (`--episodes E`): E full races from the official start that
differ only by a tiny launch perturbation (grid slot 0/1 and one forced
steering decision 48 ms after GO). The kart then drives its own race, so the
finish-time spread measures how good the policy is, not one lucky trajectory.

`--spawn-grid K --trace <own telemetry>` runs the split-time protocol
instead: K races that each start from an evenly spaced point of the race in
the state (speed, gauge, exceed gauge, nitro) our own reference trace had
there, and all finish at the line. The sum of the remaining times is a
common-random-numbers estimate of policy quality that is far less noisy than
the single start-line race. It uses only our own telemetry.

usage:
  KART_DECISION_MS=16 PYTHONPATH="$PWD/python" .venv/bin/python \
    tools/eval-multi.py runs/<run>/best.pt --actor-hidden 512 --decision-ms 16 \
    [--episodes 8] [--stochastic] [--no-mask] [--seed 1] [--out file.json] \
    [--spawn-grid 16 --trace data/telemetry/<ref>.jsonl]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from kartrl.model import ActorCritic, RunningMeanStd, expand_obs_state_dict
from kartrl.pool import WorkerPool
from kartrl.protocol import BASE_OBS_DIM, OBS_DIM, OBS_STACK_LAGS

RL_ROOT = Path(__file__).resolve().parents[1]
LAP_LENGTH = 3454.9723254442215
LAP_TARGET = 2


def load_trace(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def grid_spawns(trace, count):
    """Evenly spaced race positions carrying the reference trace's state."""
    total = LAP_LENGTH * LAP_TARGET
    spawns = []
    for i in range(count):
        s = (i + 0.5) / count * total
        # nearest reference row by route distance (skip the start rows)
        row = min(trace, key=lambda r: abs(float(r["s"]) - s))
        spawns.append({
            "kind": "mid", "s": float(s), "lane": 0.0,
            "speed": float(row["speed"]) / 3.6,
            "nitro": int(row["nitro"]),
            "instant": min(1.0, float(row["instantGauge"]) / 2000.0),
            "gauge": min(1.0, float(row["gauge"])),
            "lap": int(s // LAP_LENGTH) + 1, "startWindow": False,
        })
    return spawns


def merge_batches(batches):
    from kartrl.pool import VecBatch
    out = VecBatch([], 0)
    for name in ("obs", "reward", "episode", "steps", "distance", "speed", "lap", "flags",
                 "fail", "wall_ticks", "gauge_events", "spawn_kind", "finish_ms",
                 "boost_uses", "instant_uses", "gauge_wasted", "mask"):
        setattr(out, name, np.concatenate([getattr(b, name) for b in batches], axis=0))
    out.done = (out.flags & 1).astype(bool)
    out.finished = (out.flags & 4).astype(bool)
    out.failed = (out.flags & 8).astype(bool)
    out.reset = (out.flags & 16).astype(bool)
    return out


def load_policy(path, actor_hidden):
    data = torch.load(path, map_location="cpu", weights_only=False)
    state = data.get("model", data)
    if isinstance(state, dict) and "actor" in state and "critic" in state:
        old_dim = int(state["actor"]["trunk.0.weight"].shape[1])
        if old_dim < OBS_DIM:
            state = {
                "actor": expand_obs_state_dict(state["actor"], OBS_DIM, "trunk"),
                "critic": expand_obs_state_dict(state["critic"], OBS_DIM, "net"),
            }
    policy = ActorCritic(OBS_DIM, 256, device="cpu", actor_hidden=actor_hidden,
                         critic_hidden=256)
    policy.load_state_dict(state)
    policy.eval()
    rms = RunningMeanStd(OBS_DIM)
    rms.load_state_dict(data["rms"])
    if rms.mean.shape[0] < OBS_DIM:
        if OBS_STACK_LAGS and rms.mean.shape[0] == BASE_OBS_DIM:
            rms.expand_to_repeated(OBS_DIM, BASE_OBS_DIM)
        else:
            rms.expand_to(OBS_DIM)
    return policy, rms, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--actor-hidden", type=int, default=512)
    parser.add_argument("--decision-ms", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--no-mask", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-perturb", action="store_true",
                        help="run identical unperturbed races (only the grid slot differs)")
    parser.add_argument("--spawn-grid", type=int, default=0,
                        help="run the split-time protocol from K evenly spaced points")
    parser.add_argument("--trace", default=None,
                        help="reference telemetry for --spawn-grid (our own policy's trace)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    policy, rms, data = load_policy(args.checkpoint, args.actor_hidden)
    episodes = max(1, args.episodes)
    if args.spawn_grid > 0:
        if not args.trace:
            raise SystemExit("--spawn-grid needs --trace")
        episodes = args.spawn_grid
    pool = WorkerPool(workers=1, envs_per_worker=episodes, seed=args.seed,
                      gauge_bonus=True, log_name="eval-multi")
    if args.spawn_grid > 0:
        spawns = grid_spawns(load_trace(args.trace), episodes)
        batches = [pool.reset_one(i, 3, args.seed + i, spawns[i]) for i in range(episodes)]
        batch = merge_batches(batches)
    else:
        # Perturbed starts: env i gets grid slot i%2 and steering variant i//2.
        variants = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (0, 0), (1, 0)]
        spawns = []
        for i in range(episodes):
            slot, steer = variants[i % len(variants)]
            spawns.append({"kind": "start", "s": 0.0, "lane": float(slot), "speed": 0.0,
                           "nitro": 0, "instant": 0.0, "gauge": 0.0, "lap": 0,
                           "startWindow": True, "startSlot": int(slot),
                           "steer": 0 if args.no_perturb else steer})
        batches = [pool.reset_one(i, 3, args.seed + i, spawns[i]) for i in range(episodes)]
        batch = merge_batches(batches)
    max_steps = int(math.ceil(288.0 * 1000.0 / args.decision_ms))
    steps = np.zeros(episodes, dtype=np.int64)
    actions_log = [[] for _ in range(episodes)]
    # The worker auto-resets a terminated env into a training episode, so the
    # first termination of each env is frozen here and the loop goes on.
    frozen = np.zeros(episodes, dtype=bool)
    records = [None] * episodes
    started = time.time()
    try:
        for _ in range(max_steps):
            if frozen.all():
                break
            obs = rms.normalize(batch.obs)
            actions, _, _, _ = policy.act(obs, deterministic=not args.stochastic,
                                          mask=None if args.no_mask else batch.mask)
            for i in range(episodes):
                if not frozen[i]:
                    steer = spawns[i]["steer"] if spawns is not None else 0
                    if steer and int(steps[i]) in (3, 4):
                        actions[i, 0] = steer
                    actions_log[i].append([int(a) for a in actions[i]])
            batch = pool.step(actions)
            steps += (~frozen).astype(np.int64)
            for i in range(episodes):
                if frozen[i] or not batch.done[i]:
                    continue
                frozen[i] = True
                records[i] = {
                    "env": i,
                    "finished": bool(batch.finished[i]),
                    "finishMs": int(batch.finish_ms[i]) if batch.finished[i] else None,
                    "wallTicks": int(batch.wall_ticks[i]),
                    "failCode": int(batch.fail[i]),
                    "distance": round(float(batch.distance[i]), 1),
                    "boostUses": int(batch.boost_uses[i]),
                    "instantUses": int(batch.instant_uses[i]),
                    "gaugeWasted": round(float(batch.gauge_wasted[i]), 2),
                }
    finally:
        pool.close()

    rows = []
    for i in range(episodes):
        row = records[i] or {
            "env": i, "finished": False, "finishMs": None, "wallTicks": 0, "failCode": -1,
            "distance": round(float(batch.distance[i]), 1), "boostUses": 0,
            "instantUses": 0, "gaugeWasted": 0.0,
        }
        row["steps"] = int(steps[i])
        if spawns is not None and "steer" in spawns[i]:
            row["slot"] = int(spawns[i]["lane"])
            row["steer"] = int(spawns[i]["steer"])
        elif spawns is not None:
            row["s"] = round(spawns[i]["s"], 1)
            row["speedKmh"] = round(spawns[i]["speed"] * 3.6, 1)
        rows.append(row)
    times = [r["finishMs"] for r in rows if r["finished"]]
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "updates": data.get("meta", {}).get("updates"),
        "mode": ("split-grid" if args.spawn_grid > 0
                 else "stochastic" if args.stochastic else "perturbed-start"),
        "mask": not args.no_mask,
        "episodes": episodes,
        "finished": len(times),
        "bestMs": min(times) if times else None,
        "medianMs": int(statistics.median(times)) if times else None,
        "meanMs": round(statistics.mean(times), 1) if times else None,
        "sumMs": int(sum(times)) if (times and spawns is not None) else None,
        "walls": sum(r["wallTicks"] for r in rows),
        "wallSeconds": round(time.time() - started, 1),
        "rows": rows,
    }
    if args.out:
        Path(args.out).write_text(json.dumps({
            # single-episode output doubles as a trace-actions.mjs input
            **summary, "actions": actions_log[0] if episodes == 1 else actions_log,
            # trace-actions.mjs / export-ksv.mjs replay format: spawn + actions
            "spawn": ({k: v for k, v in spawns[0].items() if k != "steer"}
                      if spawns is not None else None),
            "spawns": [{k: v for k, v in sp.items() if k != "steer"} for sp in spawns]
            if spawns is not None else None,
            "startSlot": int(spawns[0]["lane"]) if spawns is not None and "steer" in spawns[0] else None,
        }))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))
    for r in rows:
        print("  " + json.dumps(r))


if __name__ == "__main__":
    main()
