"""Audit the exploration that the current policy actually offers.

Deterministic pass: at every decision of the policy's own benchmark race,
record the masked per-head distribution, the greedy action, the probability
of sampling a different joint action (1 - product of greedy head probs), the
per-head alternative mass, and the probability of pressing nitro when it is
available but the greedy policy does not press it.

Stochastic pass: run N races sampled from the same policy and compare their
finish time, nitro/instant use, no-nitro time, and fraction of decisions whose
action differs from the greedy action.

Diagnostic only: nothing is trained or exported.

usage:
  PYTHONPATH=python KART_DECISION_MS=16 .venv/bin/python tools/explore-audit.py \
    runs/es6b-20261212/best.pt --out /tmp/explore-n913 --stochastic 8
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "python"))

from kartrl.pool import WorkerPool  # noqa: E402
from kartrl.train import Trainer, parse_args  # noqa: E402

HEAD_NAMES = ("dir", "throttle", "drift", "nitro", "instant")


def start_spawn():
    return {"kind": "start", "s": 0.0, "lane": 0.0, "speed": 0.0, "nitro": 0,
            "instant": 0.0, "gauge": 0.0, "lap": 0, "startWindow": True, "startSlot": 0}


def probs_for(policy, obs_norm, mask):
    obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=policy.device)
    dists = policy._dists(obs_t, mask)
    return [d.probs.detach().cpu().numpy() for d in dists]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("init")
    ap.add_argument("--out", default="/tmp/explore-audit")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--stochastic", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=15000)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    base_argv = ["--stage", "3", "--decision-ms", "16", "--time-cost-per-second", "10",
                 "--actor-hidden", "512", "--no-export", "--init", args.init,
                 "--seed", str(args.seed), "--run-dir", str(out.parent)]
    trainer = Trainer(parse_args(base_argv))
    trainer.policy.eval()
    dt = 0.016

    # ---------------------------------------------------------- deterministic
    pool = WorkerPool(workers=1, envs_per_worker=1, seed=args.seed + 700000,
                      gauge_bonus=False, log_name="explore-audit-det")
    b = pool.reset_one(0, 3, args.seed + 700000, start_spawn())
    rows = []
    novel_probs = []
    per_head_alt = {h: [] for h in HEAD_NAMES}
    nitro_press_candidates = []
    release_candidates = []
    steps = 0
    t0 = time.time()
    while not bool(b.done[0]) and steps < args.max_steps:
        obs = trainer.rms.normalize(b.obs)
        mask = b.mask
        probs = probs_for(trainer.policy, obs, mask)
        greedy = [int(np.argmax(p[0])) for p in probs]
        p_greedy_heads = [float(p[0][greedy[i]]) for i, p in enumerate(probs)]
        p_all_greedy = float(np.prod(p_greedy_heads))
        p_new = 1.0 - p_all_greedy
        ent = []
        for p in probs:
            q = p[0].copy()
            q = q[q > 0]
            ent.append(float(-np.sum(q * np.log(q))))
        row = {
            "step": steps, "t": int(b.steps[0] * 16), "distance": float(b.distance[0]),
            "speed": float(b.speed[0]), "lap": int(b.lap[0]),
            "boost_state": int(b.boost_state[0]), "boost_uses": int(b.boost_uses[0]),
            "greedy": greedy, "p_greedy_heads": p_greedy_heads,
            "p_all_greedy": p_all_greedy, "p_new": p_new, "entropy": ent,
        }
        # Nitro is available but the greedy policy does not press it.
        nitro_avail = bool(mask[0, 10])
        if nitro_avail and greedy[3] == 0 and int(b.boost_state[0]) not in (3, 4, 10):
            p_press = float(probs[3][0][1])
            row["p_nitro_press_when_greedy_off"] = p_press
            nitro_press_candidates.append(p_press)
        # A running booster: the release head cancels it.
        if int(b.boost_state[0]) in (3, 4, 10):
            row["p_throttle_release_during_boost"] = float(probs[1][0][1])
            release_candidates.append(float(probs[1][0][1]))
        rows.append(row)
        novel_probs.append(p_new)
        for i, h in enumerate(HEAD_NAMES):
            per_head_alt[h].append(1.0 - p_greedy_heads[i])
        b = pool.step(np.asarray([greedy], dtype=np.int64))
        steps += 1
    det_finish = int(b.finish_ms[0]) if bool(b.finished[0]) else None
    det_boost = int(b.boost_uses[0]); det_inst = int(b.instant_uses[0])
    det_waste = float(b.gauge_wasted[0]); det_walls = int(b.wall_ticks[0])
    pool.close()
    det = {
        "checkpoint": str(args.init), "steps": steps, "finish_ms": det_finish,
        "boost_uses": det_boost, "instant_uses": det_inst, "gauge_wasted": det_waste,
        "wall_ticks": det_walls,
        "mean_p_new": float(np.mean(novel_probs)),
        "median_p_new": float(np.median(novel_probs)),
        "frac_p_new_gt_0.5": float(np.mean(np.asarray(novel_probs) > 0.5)),
        "frac_p_new_gt_0.9": float(np.mean(np.asarray(novel_probs) > 0.9)),
        "per_head_alt_mean": {h: float(np.mean(v)) for h, v in per_head_alt.items()},
        "nitro_candidates": len(nitro_press_candidates),
        "nitro_press_mean": float(np.mean(nitro_press_candidates)) if nitro_press_candidates else None,
        "nitro_press_p90": float(np.percentile(nitro_press_candidates, 90)) if nitro_press_candidates else None,
        "release_candidates": len(release_candidates),
        "release_mean": float(np.mean(release_candidates)) if release_candidates else None,
        "elapsed_sec": time.time() - t0,
    }

    # ------------------------------------------------------------- stochastic
    stoch = []
    if args.stochastic > 0:
        n = args.stochastic
        spool = WorkerPool(workers=1, envs_per_worker=n, seed=args.seed + 800000,
                           gauge_bonus=False, log_name="explore-audit-stoch")
        # Rebuild one batch over all envs.
        from kartrl.pool import merge_batches
        sb = merge_batches([spool.reset_one(i, 3, args.seed + 800000 + i, start_spawn())
                            for i in range(n)])
        novel = np.zeros(n); acts = np.zeros(n); no_nitro = np.zeros(n)
        min_speed = np.full(n, 1e9); max_speed = np.zeros(n)
        finished = np.zeros(n, dtype=bool); finish_ms = np.zeros(n, dtype=np.int64)
        boost = np.zeros(n, dtype=np.int64); inst = np.zeros(n, dtype=np.int64)
        waste = np.zeros(n); walls = np.zeros(n, dtype=np.int64)
        for step in range(args.max_steps):
            alive = ~finished
            if not alive.any():
                break
            obs = trainer.rms.normalize(sb.obs)
            greedy = trainer.policy.greedy_actions(obs, mask=sb.mask)
            sample, _, _, _ = trainer.policy.act(obs, deterministic=False, mask=sb.mask)
            novel += alive * np.any(sample != greedy, axis=1)
            acts += alive
            no_nitro += alive * (~np.isin(sb.boost_state, [3, 4, 10]))
            min_speed = np.where(alive, np.minimum(min_speed, sb.speed), min_speed)
            max_speed = np.where(alive, np.maximum(max_speed, sb.speed), max_speed)
            sb = spool.step(sample)
            newly = bool(sb.done.any())
            if newly:
                for i in range(n):
                    if not finished[i] and bool(sb.done[i]):
                        finished[i] = True
                        finish_ms[i] = int(sb.finish_ms[i]) if bool(sb.finished[i]) else -1
                        boost[i] = int(sb.boost_uses[i]); inst[i] = int(sb.instant_uses[i])
                        waste[i] = float(sb.gauge_wasted[i]); walls[i] = int(sb.wall_ticks[i])
        spool.close()
        for i in range(n):
            stoch.append({
                "env": i, "finished": bool(finished[i]), "finish_ms": int(finish_ms[i]),
                "boost_uses": int(boost[i]), "instant_uses": int(inst[i]),
                "gauge_wasted": float(waste[i]), "wall_ticks": int(walls[i]),
                "novel_fraction": float(novel[i] / max(1, acts[i])),
                "no_nitro_sec": float(no_nitro[i] * dt),
                "min_speed": float(min_speed[i]), "max_speed": float(max_speed[i]),
                "steps": int(acts[i]),
            })

    summary = {"deterministic": det, "stochastic": stoch}
    with open(f"{out}.summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(f"{out}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
