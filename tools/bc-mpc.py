"""Behaviour cloning of mutation-MPC races into the policy (DAgger step).

tools/mpc-probe.py drives a race with the policy plus searched mutations and
logs the executed actions. This tool replays those action logs on the real
engine (deterministic, bit-exact), pairs every decision with the observation
the policy saw, and fine-tunes the actor on them with a KL anchor to the
starting policy so the untouched decisions stay where they are.

Decisions that the MPC overrode (the mutated part of an accepted plan inside
its commit window) get weight --override-weight; the rest are the policy's own
actions and mostly act as a regulariser.

usage:
  KART_DECISION_MS=16 PYTHONPATH="$PWD/python" .venv/bin/python tools/bc-mpc.py \
    runs/es6b-20261212/best.pt runs/mpc-probe/full-slot0.json runs/mpc-probe/full-slot1.json \
    --out runs/bc-mpc/<name>/bc.pt [--epochs 10 --lr 1e-5 --override-weight 4 --kl 1.0]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "python"))

_spec = importlib.util.spec_from_file_location("eval_multi", RL_ROOT / "tools" / "eval-multi.py")
eval_multi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_multi)
load_policy = eval_multi.load_policy  # noqa: E402
from kartrl.model import ActorCritic  # noqa: E402
from kartrl.pool import WorkerPool  # noqa: E402
from kartrl.protocol import ACTION_DIMS, OBS_DIM  # noqa: E402

HEAD_OFFSETS = np.cumsum([0] + list(ACTION_DIMS[:-1])).tolist()


def override_mask(result, length):
    """True for decisions whose executed action came from an accepted plan."""
    mask = np.zeros(length, dtype=bool)
    commit = int(result["commit"])
    for entry in result["overrideLog"]:
        base = int(entry["step"])
        for _head, _value, start, span in entry["plan"]:
            lo = base + int(start)
            hi = min(base + commit, lo + int(span))
            mask[lo:max(lo, hi)] = True
    return mask


def replay(result, seed):
    """Observations and masks seen along one logged race."""
    actions = result["actions"]
    pool = WorkerPool(workers=1, envs_per_worker=1, seed=seed, gauge_bonus=False,
                      log_name="bc-mpc")
    try:
        batch = pool.reset_one(0, 3, seed, result["spawn"])
        obs = [batch.obs[0].copy()]
        masks = [batch.mask[0].copy()]
        for action in actions:
            batch = pool.step_one(0, action)
            obs.append(batch.obs[0].copy())
            masks.append(batch.mask[0].copy())
            if bool(batch.done[0]):
                break
    finally:
        pool.close()
    n = len(actions)
    return (np.stack(obs[:n]), np.stack(masks[:n]),
            np.asarray(actions, dtype=np.int64), float(batch.distance[0]),
            int(batch.finish_ms[0]) if bool(batch.finished[0]) else None)


def masked_logits(policy, obs_t, mask_t):
    logits = policy.actor(obs_t)
    return [logit.masked_fill(~mask_t[:, start:start + size], policy.MASK_FILL)
            for logit, (start, size) in zip(logits, policy._head_slices())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("init")
    ap.add_argument("races", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--actor-hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--override-weight", type=float, default=4.0)
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    policy, rms, data = load_policy(args.init, args.actor_hidden)
    anchor = ActorCritic(OBS_DIM, 256, device="cpu", actor_hidden=args.actor_hidden,
                         critic_hidden=256)
    anchor.load_state_dict(policy.state_dict())
    anchor.eval()
    for param in anchor.parameters():
        param.requires_grad_(False)

    obs_all, mask_all, act_all, weight_all = [], [], [], []
    for path in args.races:
        result = json.loads(Path(path).read_text())
        obs, masks, actions, distance, finish_ms = replay(result, args.seed)
        if finish_ms is not None and result.get("finishMs") not in (None, finish_ms):
            print(f"[bc] WARNING {path}: replay finish {finish_ms} != logged "
                  f"{result.get('finishMs')}", flush=True)
        over = override_mask(result, len(actions))
        print(f"[bc] {path}: {len(actions)} decisions, {int(over.sum())} overridden, "
              f"distance {distance:.1f}, finish {finish_ms}", flush=True)
        obs_all.append(obs)
        mask_all.append(masks)
        act_all.append(actions)
        weight_all.append(np.where(over, args.override_weight, 1.0))
    obs_t = torch.as_tensor(rms.normalize(np.concatenate(obs_all)), dtype=torch.float32)
    mask_t = torch.as_tensor(np.concatenate(mask_all), dtype=torch.bool)
    act_t = torch.as_tensor(np.concatenate(act_all), dtype=torch.long)
    weight_t = torch.as_tensor(np.concatenate(weight_all), dtype=torch.float32)
    n = obs_t.shape[0]
    print(f"[bc] dataset {n} decisions, override weight {args.override_weight}, "
          f"kl {args.kl}, lr {args.lr}", flush=True)

    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    policy.train()
    started = time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(n)
        total = ce_total = kl_total = 0.0
        agree = 0
        for start in range(0, n, args.batch):
            idx = torch.as_tensor(order[start:start + args.batch])
            logits = masked_logits(policy, obs_t[idx], mask_t[idx])
            with torch.no_grad():
                base_logits = masked_logits(anchor, obs_t[idx], mask_t[idx])
            loss_ce = torch.zeros((), dtype=torch.float32)
            loss_kl = torch.zeros((), dtype=torch.float32)
            for head, size in enumerate(ACTION_DIMS):
                logp = F.log_softmax(logits[head], dim=-1)
                target = act_t[idx, head]
                loss_ce = loss_ce + (F.nll_loss(logp, target, reduction="none")
                                     * weight_t[idx]).sum()
                base_p = F.softmax(base_logits[head], dim=-1)
                loss_kl = loss_kl + (base_p * (F.log_softmax(base_logits[head], dim=-1)
                                               - logp)).sum(dim=-1).sum()
                agree += int((logits[head].argmax(dim=-1) == target).sum())
            loss = (loss_ce + args.kl * loss_kl) / idx.shape[0]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), 0.5)
            optimizer.step()
            total += idx.shape[0]
            ce_total += float(loss_ce)
            kl_total += float(loss_kl)
        print(f"[bc] epoch {epoch + 1}/{args.epochs} ce {ce_total / total:.4f} "
              f"kl {kl_total / total:.4f} agreement {agree / (total * len(ACTION_DIMS)):.4f} "
              f"{time.time() - started:.0f}s", flush=True)
    policy.eval()
    torch.save({"model": {"actor": policy.actor.state_dict(),
                          "critic": policy.critic.state_dict()},
                "rms": rms.state_dict(),
                "meta": {"stage": 3, "source": "bc-mpc", "init": str(Path(args.init).resolve()),
                         "races": [str(Path(p).resolve()) for p in args.races],
                         "epochs": args.epochs, "lr": args.lr, "kl": args.kl,
                         "overrideWeight": args.override_weight}},
               out_path)
    print(f"[bc] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
