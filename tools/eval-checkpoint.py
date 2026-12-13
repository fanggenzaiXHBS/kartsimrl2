"""Deterministic single-episode evaluation of a checkpoint (diagnostic aid).

Runs the current policy on the official start spawn through a fresh 1-env
worker, writes the same actions JSON format as the trainer's best exports so
tools/trace-actions.mjs can replay it. This never feeds training.

usage:
  PYTHONPATH="$PWD/python" .venv/bin/python tools/eval-checkpoint.py \
    runs/<run>/ckpt.pt /tmp/eval.actions.json [--actor-hidden 512]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from kartrl.model import ActorCritic, RunningMeanStd, expand_obs_state_dict
from kartrl.pool import WorkerPool
from kartrl.protocol import BASE_OBS_DIM, OBS_DIM, OBS_STACK_LAGS

RL_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--actor-hidden", type=int, default=512)
    parser.add_argument("--decision-ms", type=int, default=32)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--commit-pending", type=float, default=0.0,
                        help="diagnostic: release drift when obs pending/cap >= this")
    parser.add_argument("--no-mask", action="store_true",
                        help="ignore the environment action mask (pre-mask behaviour)")
    args = parser.parse_args()

    data = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = data.get("model", data)
    if isinstance(state, dict) and "actor" in state and "critic" in state:
        old_dim = int(state["actor"]["trunk.0.weight"].shape[1])
        if old_dim < OBS_DIM:
            state = {
                "actor": expand_obs_state_dict(state["actor"], OBS_DIM, "trunk"),
                "critic": expand_obs_state_dict(state["critic"], OBS_DIM, "net"),
            }
    policy = ActorCritic(OBS_DIM, 256, device="cpu", actor_hidden=args.actor_hidden,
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

    pool = WorkerPool(workers=1, envs_per_worker=1, seed=args.seed, gauge_bonus=True,
                      log_name="eval-checkpoint")
    spawn = {"kind": "start", "s": 0, "lane": 0, "speed": 0, "nitro": 0,
             "instant": 0, "gauge": 0, "lap": 0, "startWindow": True}
    batch = pool.reset_one(0, 1, args.seed, spawn)
    max_steps = int(math.ceil(288.0 * 1000.0 / args.decision_ms))
    actions = []
    finished = False
    wall_ticks = 0
    finish_ms = 0
    boost_uses = 0
    instant_uses = 0
    gauge_wasted = 0.0
    started = time.time()
    try:
        for _ in range(max_steps):
            obs = rms.normalize(batch.obs)
            action, _, _, _ = policy.act(obs, deterministic=True,
                                         mask=None if args.no_mask else batch.mask)
            row = [int(a) for a in action[0]]
            actions.append(row)
            batch = pool.step_one(0, actions[-1])
            wall_ticks = int(batch.wall_ticks[0])
            finish_ms = int(batch.finish_ms[0])
            boost_uses = int(batch.boost_uses[0])
            instant_uses = int(batch.instant_uses[0])
            gauge_wasted = float(batch.gauge_wasted[0])
            if batch.finished[0]:
                finished = True
                break
            if batch.done[0]:
                break
    finally:
        pool.close()

    payload = {
        "version": 1,
        "stage": int(data.get("meta", {}).get("stage", 3)),
        "track": "village_R01",
        "decisionMs": args.decision_ms,
        "spawn": spawn,
        "actions": actions,
        "finishTimeMs": finish_ms if finished else None,
        "finished": finished,
        "wallTicks": wall_ticks,
        "boostUses": boost_uses,
        "instantUses": instant_uses,
        "gaugeWasted": round(gauge_wasted, 2),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "updates": data.get("meta", {}).get("updates"),
        "evaluatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "wallSeconds": round(time.time() - started, 1),
    }
    Path(args.out).write_text(json.dumps(payload))
    print(json.dumps({k: payload[k] for k in
                      ("finished", "finishTimeMs", "wallTicks", "boostUses", "instantUses",
                       "gaugeWasted", "updates", "wallSeconds")}))


if __name__ == "__main__":
    main()
