"""Mutation MPC probe: search multi-step key mutations with the real engine.

At every planning step the policy's own greedy plan over the next --horizon
decisions is rolled out on the real simulator (candidate 0). Every other
candidate is the same closed-loop policy plan with one or two random
mutations: a direction / throttle / drift override held for 2-32 decisions, or
a single nitro / instant press. A candidate is scored by the real reward it
collects over the horizon plus --value-weight times the critic's value at the
end (0 = pure greedy progress, 1 = the usual MPC objective). If the best
candidate beats the policy's own plan by more than --delta reward metres
(10 m = 1 s), its first --commit decisions are executed and the rest is
dropped; the search then runs again from the new state.

All candidates live in one worker pool and are kept on the same real state:
save_all before the search, restore_all after it, then every env steps the
committed actions. Nothing here trains or exports a policy.

usage:
  KART_DECISION_MS=16 PYTHONPATH="$PWD/python" .venv/bin/python \
    tools/mpc-probe.py runs/es6b-20261212/best.pt --steps 750 --out /tmp/mpc.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "python"))
os.environ.setdefault("KART_TIME_COST_PER_SECOND", "10")

_spec = importlib.util.spec_from_file_location("eval_multi", RL_ROOT / "tools" / "eval-multi.py")
eval_multi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_multi)
load_policy = eval_multi.load_policy  # noqa: E402
from kartrl.pool import WorkerPool, merge_batches  # noqa: E402
from kartrl.protocol import ACTION_DIMS  # noqa: E402

HEAD_OFFSETS = np.cumsum([0] + list(ACTION_DIMS[:-1])).tolist()
DNF_PENALTY = 1000.0


def sample_mutation(rng, horizon, cfg):
    """One mutation [head, value or None, start decision, length]."""
    near = cfg["near"]
    if rng.random() < cfg["pulse"]:
        head = 3 if rng.random() < 0.6 else 4
        return [head, None, int(rng.integers(0, near)), 1]
    if rng.random() < cfg["suppress"]:
        # hold nitro / instant unpressed for a while (the policy's own press
        # inside the window is then replaced by "no press")
        head = 3 if rng.random() < 0.6 else 4
        start = int(rng.integers(0, near))
        length = int(rng.choice(cfg["lengths"]))
        return [head, None, start, min(length, horizon - start)]
    head = int(rng.choice([0, 1, 2], p=[0.45, 0.25, 0.30]))
    start = int(rng.integers(0, near))
    length = int(rng.choice(cfg["lengths"]))
    return [head, None, start, min(length, horizon - start)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("init")
    ap.add_argument("--out", default=str(RL_ROOT / "runs" / "mpc-probe" / "result.json"))
    ap.add_argument("--from-step", type=int, default=0)
    ap.add_argument("--steps", type=int, default=750)
    ap.add_argument("--horizon", type=int, default=125)
    ap.add_argument("--commit", type=int, default=8)
    ap.add_argument("--candidates", type=int, default=48)
    ap.add_argument("--iterations", type=int, default=1)
    ap.add_argument("--delta", type=float, default=0.3)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--near", type=int, default=48,
                    help="mutations start within the first NEAR decisions of the horizon")
    ap.add_argument("--mut-lengths", default="2,4,8,16,32",
                    help="hold lengths a mutation may take, in decisions")
    ap.add_argument("--mut-min", type=int, default=1)
    ap.add_argument("--mut-max", type=int, default=2)
    ap.add_argument("--pulse", type=float, default=0.15,
                    help="probability that a mutation is a single nitro / instant press")
    ap.add_argument("--suppress", type=float, default=0.0,
                    help="probability that a mutation holds nitro / instant unpressed")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--actor-hidden", type=int, default=512)
    ap.add_argument("--policy-only", action="store_true",
                    help="drive the policy alone (reference run, no search)")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    policy, rms, data = load_policy(args.init, args.actor_hidden)
    policy.eval()
    rng = np.random.default_rng(args.seed)
    K = 1 if args.policy_only else max(2, args.candidates)
    workers = 1 if K <= 4 else min(4, K // 4)
    per_worker = int(np.ceil(K / workers))
    pool = WorkerPool(workers=workers, envs_per_worker=per_worker, seed=args.seed,
                      gauge_bonus=False, log_name="mpc-probe")
    K = pool.n_envs
    spawn = {"kind": "start", "s": 0.0, "lane": float(args.slot), "speed": 0.0, "nitro": 0,
             "instant": 0.0, "gauge": 0.0, "lap": 0, "startWindow": True,
             "startSlot": int(args.slot)}
    batch = merge_batches([pool.reset_one(i, 3, args.seed, spawn) for i in range(K)])

    def rollout(mutations):
        """Score every candidate from the current (real) state.

        mutations[i] is candidate i's list of [head, value, start, length].
        Returns J (K,), each candidate's resolved mutation list, the reward
        sums and the number of crashes.
        """
        b = batch
        cum = np.zeros(K, dtype=np.float64)
        alive = np.ones(K, dtype=bool)
        resolved = [[list(m) for m in mutations[i]] for i in range(K)]
        for t in range(args.horizon):
            obs = rms.normalize(b.obs)
            acts = policy.greedy_actions(obs, mask=b.mask).astype(np.int64)
            for i in range(K):
                for m in resolved[i]:
                    head, value, start, length = m
                    if not (start <= t < start + length):
                        continue
                    base_value = int(acts[i, head])
                    if value is None:
                        valid = [k for k in range(ACTION_DIMS[head])
                                 if b.mask[i, HEAD_OFFSETS[head] + k] and k != base_value]
                        if not valid:
                            continue
                        value = int(rng.choice(valid))
                        m[1] = value
                    if b.mask[i, HEAD_OFFSETS[head] + value]:
                        acts[i, head] = value
            b = pool.step(acts)
            cum += np.where(alive, b.reward, 0.0)
            alive &= ~b.done
            if not alive.any():
                break
        if args.value_weight:
            obs = rms.normalize(b.obs)
            with torch.no_grad():
                _, _, value, _ = policy.act(obs, deterministic=True, mask=b.mask)
            terminal = args.value_weight * value.astype(np.float64)
        else:
            terminal = np.zeros(K, dtype=np.float64)
        J = np.where(alive, cum + terminal, cum - DNF_PENALTY)
        crashed = int((~alive).sum())
        plans = [[m for m in resolved[i] if m[1] is not None] for i in range(K)]
        return J, plans, cum, crashed

    t0 = time.time()
    step = 0
    end_step = args.from_step + args.steps
    if args.from_step > 0:
        # drive the policy alone up to the point where the search starts
        for _ in range(args.from_step):
            acts = policy.greedy_actions(rms.normalize(batch.obs), mask=batch.mask).astype(np.int64)
            batch = pool.step(np.tile(acts[0], (K, 1)))
            step += 1
            if bool(batch.done[0]):
                break
    start_distance = float(batch.distance[0])
    cfg = {"near": min(args.near, args.horizon),
           "lengths": [int(v) for v in args.mut_lengths.split(",") if v.strip()],
           "pulse": args.pulse, "suppress": args.suppress}
    actions_log = []
    overrides = []
    gain_stats = []
    real_rewards = 0.0
    wall_ticks = 0
    while step < end_step and not bool(batch.done[0]):
        accepted = []
        gain = 0.0
        if not args.policy_only:
            pool.save_all(0)
            mutations = [[] for _ in range(K)]
            for i in range(1, K):
                for _ in range(int(rng.integers(args.mut_min, args.mut_max + 1))):
                    mutations[i].append(sample_mutation(rng, args.horizon, cfg))
            J, plans, _cum, _crashed = rollout(mutations)
            base_J = float(J[0])
            j = int(np.argmax(J[1:])) + 1
            best_J, best_plan = float(J[j]), plans[j]
            gains = J[1:] - base_J
            gain_stats.append({
                "step": step, "best": round(float(gains.max()), 3),
                "n05": int((gains > 0.05).sum()), "n30": int((gains > 0.3).sum()),
                "n100": int((gains > 1.0).sum()), "crashed": _crashed,
            })
            for _ in range(1, args.iterations):
                mutations = [list(best_plan) for _ in range(K)]
                for i in range(1, K):
                    for _ in range(int(rng.integers(args.mut_min, args.mut_max + 1))):
                        mutations[i].append(sample_mutation(rng, args.horizon, cfg))
                pool.restore_all(0)
                J, plans, _cum, _crashed = rollout(mutations)
                j = int(np.argmax(J))
                if float(J[j]) > best_J:
                    best_J, best_plan = float(J[j]), plans[j]
            pool.restore_all(0)
            gain = best_J - base_J
            if gain > args.delta and best_plan:
                accepted = best_plan
        first_step = step
        for t in range(min(args.commit, end_step - step)):
            acts = policy.greedy_actions(rms.normalize(batch.obs),
                                         mask=batch.mask).astype(np.int64)
            chosen = acts[0].copy()
            for head, value, start, length in accepted:
                if (start <= t < start + length
                        and batch.mask[0, HEAD_OFFSETS[head] + value]):
                    chosen[head] = value
            batch = pool.step(np.tile(chosen, (K, 1)))
            real_rewards += float(batch.reward[0])
            wall_ticks += int(batch.wall_ticks[0])
            actions_log.append(chosen.tolist())
            step += 1
            if bool(batch.done[0]):
                break
        if accepted:
            overrides.append({"step": first_step, "gain": round(gain, 3),
                              "plan": accepted})
        if step % 80 < args.commit:
            print(f"[mpc] step {step} dist {float(batch.distance[0]):.1f} "
                  f"overrides {len(overrides)} walls {wall_ticks} "
                  f"{time.time() - t0:.0f}s", flush=True)
    finished = bool(batch.finished[0])
    failed = bool(batch.failed[0])
    distance = float(batch.distance[0])
    pool.close()
    result = {
        "init": str(Path(args.init).resolve()),
        "policyOnly": args.policy_only,
        "fromStep": args.from_step, "steps": args.steps, "endStep": step,
        "horizon": args.horizon, "commit": args.commit, "candidates": K,
        "iterations": args.iterations, "delta": args.delta,
        "mutLengths": cfg["lengths"], "mutMin": args.mut_min, "mutMax": args.mut_max,
        "pulse": args.pulse, "suppress": args.suppress, "near": cfg["near"],
        "valueWeight": args.value_weight, "slot": args.slot, "seed": args.seed,
        "finished": finished, "failed": failed,
        "finishMs": int(batch.finish_ms[0]) if finished else None,
        "startDistance": round(start_distance, 2),
        "distance": round(distance, 2),
        "covered": round(distance - start_distance, 2),
        "realReward": round(real_rewards, 2),
        "wallTicks": wall_ticks, "overrides": len(overrides),
        "wallSeconds": round(time.time() - t0, 1),
        "overrideLog": overrides,
        "gainStats": gain_stats,
        "spawn": spawn, "actions": actions_log,
    }
    out_path.write_text(json.dumps(result))
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("overrideLog", "gainStats", "actions", "spawn")}))
    print(f"overrides: " + ", ".join(
        f"{o['step']}:{o['gain']:+.2f}" for o in overrides[:40]))


if __name__ == "__main__":
    main()
