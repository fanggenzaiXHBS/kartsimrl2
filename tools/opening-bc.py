"""Learn the benchmark opening as a closed-loop state->action policy.

The benchmark key file is open-loop; replaying it later diverges.  This tool
replays only the first `--prefix-ms` of the benchmark in our own environment,
collects (observation, mask, action) pairs, and fine-tunes the actor's heads
(trunk frozen by default) to imitate that opening.  It then measures:
  * the learned opening's closed-loop state at the handover,
  * a full race with the learned opening then the base policy,
  * a full race with the learned policy throughout.
Diagnostic / imitation only; nothing is submitted as a record.

usage:
  PYTHONPATH=python KART_DECISION_MS=16 .venv/bin/python tools/opening-bc.py \
    runs/es6b-20261212/best.pt --out runs/opening-bc-20261212 --prefix-ms 4000
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "python"))
from kartrl.pool import WorkerPool  # noqa: E402
from kartrl.train import Trainer, parse_args  # noqa: E402


def start_spawn():
    return {"kind": "start", "s": 0.0, "lane": 0.0, "speed": 0.0, "nitro": 0,
            "instant": 0.0, "gauge": 0.0, "lap": 0, "startWindow": True, "startSlot": 0}


def benchmark_actions(path, prefix_ms):
    d = json.load(open(path)); edges = d["edges"]
    held = set(); ei = 0; out = []
    for t in range(0, prefix_ms, 16):
        while ei < len(edges) and edges[ei][0] <= t:
            _, aid, down = edges[ei]
            if down: held.add(aid)
            else: held.discard(aid)
            ei += 1
        out.append([(1 if 0 in held else 0) + (2 if 1 in held else 0),
                    2 if 3 in held else (0 if 2 in held else 1),
                    1 if 4 in held else 0, 1 if 5 in held else 0, 1 if 8 in held else 0])
    return np.asarray(out, dtype=np.int64)


def masked_ce(policy, obs_t, actions_t, mask_t):
    logits = policy.actor(obs_t)
    loss = 0.0
    start = 0
    for h, size in enumerate(policy.actor.action_dims):
        logit = logits[h]
        m = mask_t[:, start:start + size]
        logit = logit.masked_fill(~m, -1e9)
        loss = loss + F.cross_entropy(logit, actions_t[:, h])
        start += size
    return loss / len(policy.actor.action_dims)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("init")
    ap.add_argument("--bench", default="城镇高速-疾影迅-双圈-1分32秒320-按键.json")
    ap.add_argument("--out", default=str(RL_ROOT / "runs" / "opening-bc"))
    ap.add_argument("--prefix-ms", type=int, default=4000)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--train-all", action="store_true")
    ap.add_argument("--seed", type=int, default=9090)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    acts = benchmark_actions(args.bench, args.prefix_ms)

    base = ["--stage", "3", "--decision-ms", "16", "--time-cost-per-second", "10",
            "--actor-hidden", "512", "--no-export", "--init", args.init,
            "--seed", str(args.seed), "--run-dir", str(out / "trainer")]
    trainer = Trainer(parse_args(base))
    base_trainer = Trainer(parse_args(base + ["--run-dir", str(out / "base")]))
    trainer.policy.train(); base_trainer.policy.eval()

    pool = WorkerPool(workers=1, envs_per_worker=1, seed=args.seed + 1000,
                      gauge_bonus=False, log_name="opening-bc")
    b = pool.reset_one(0, 3, args.seed + 1000, start_spawn())
    obs_rows, act_rows, mask_rows, state_rows = [], [], [], []
    for i in range(len(acts)):
        obs_rows.append(b.obs[0].copy()); act_rows.append(acts[i].copy()); mask_rows.append(b.mask[0].copy())
        state_rows.append({"i": i, "t": i * 16, "s": float(b.distance[0]), "speed": float(b.speed[0]),
                           "gauge": float(b.obs[0][14]), "boost_state": int(b.boost_state[0])})
        b = pool.step(acts[i:i + 1])
    hand = {"t": len(acts) * 16, "s": float(b.distance[0]), "speed": float(b.speed[0]),
            "gauge": float(b.obs[0][14]), "committed": float(b.obs[0][25] if False else 0.0)}
    # raw observation gauge channels are enough for the handover comparison
    np.savez(out / "opening.npz", obs=np.stack(obs_rows), actions=np.stack(act_rows),
             masks=np.stack(mask_rows))
    json.dump({"handover": hand, "states": state_rows[-5:], "n": len(acts)},
              open(out / "opening.json", "w"), indent=2)

    # ---- BC fine-tune
    obs_t = torch.as_tensor(np.stack(obs_rows), dtype=torch.float32)
    act_t = torch.as_tensor(np.stack(act_rows), dtype=torch.long)
    mask_t = torch.as_tensor(np.stack(mask_rows), dtype=torch.bool)
    obs_norm = torch.as_tensor(trainer.rms.normalize(np.stack(obs_rows)), dtype=torch.float32)
    if not args.train_all:
        for p in trainer.policy.actor.trunk.parameters():
            p.requires_grad_(False)
    params = [p for p in trainer.policy.actor.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed)
    losses = []
    for step in range(args.steps):
        idx = torch.randint(0, len(obs_norm), (args.batch,), generator=gen)
        opt.zero_grad()
        loss = masked_ce(trainer.policy, obs_norm[idx], act_t[idx], mask_t[idx])
        loss.backward(); opt.step()
        losses.append(float(loss))
        if (step + 1) % 25 == 0:
            print(f"[bc] step {step+1} loss {np.mean(losses[-25:]):.4f}", flush=True)
    payload = {"model": trainer.policy.state_dict(), "rms": trainer.rms.state_dict(),
               "meta": {"opening": str(args.bench), "prefixMs": args.prefix_ms,
                        "steps": args.steps, "loss": float(np.mean(losses[-25:]))}}
    torch.save(payload, out / "best.pt")
    print(json.dumps({"bc_loss": float(np.mean(losses[-25:])), "handover_replay": hand}), flush=True)

    # ---- evaluate the learned opening closed-loop, then hand over
    def norm(rows): return trainer.rms.normalize(rows)
    # learned opening alone for prefix, then base policy
    b2 = pool.reset_one(0, 3, args.seed + 2000, start_spawn())
    for i in range(len(acts)):
        obs = norm(b2.obs)
        a = trainer.policy.greedy_actions(obs, mask=b2.mask)
        b2 = pool.step(a)
    learned_hand = {"s": float(b2.distance[0]), "speed": float(b2.speed[0]),
                    "gauge": float(b2.obs[0][14]), "boost_uses": int(b2.boost_uses[0])}
    # continuation with the base policy
    steps = len(acts); done = bool(b2.done[0])
    while not done and steps < 15000:
        obs = norm(b2.obs)
        a = base_trainer.policy.greedy_actions(obs, mask=b2.mask)
        b2 = pool.step(a); steps += 1; done = bool(b2.done[0])
    hybrid = {"finished": bool(b2.finished[0]), "finish_ms": int(b2.finish_ms[0]) if bool(b2.finished[0]) else None,
              "boost_uses": int(b2.boost_uses[0]), "instant_uses": int(b2.instant_uses[0]),
              "gauge_wasted": float(b2.gauge_wasted[0]), "walls": int(b2.wall_ticks[0]),
              "learned_handover": learned_hand}
    # learned policy for the whole race
    b3 = pool.reset_one(0, 3, args.seed + 3000, start_spawn())
    steps = 0; done = bool(b3.done[0])
    while not done and steps < 15000:
        obs = norm(b3.obs)
        a = trainer.policy.greedy_actions(obs, mask=b3.mask)
        b3 = pool.step(a); steps += 1; done = bool(b3.done[0])
    full = {"finished": bool(b3.finished[0]), "finish_ms": int(b3.finish_ms[0]) if bool(b3.finished[0]) else None,
            "boost_uses": int(b3.boost_uses[0]), "instant_uses": int(b3.instant_uses[0]),
            "gauge_wasted": float(b3.gauge_wasted[0]), "walls": int(b3.wall_ticks[0])}
    pool.close()
    result = {"handover_replay": hand, "learned_handover": learned_hand, "hybrid": hybrid, "full": full,
              "bc_loss": float(np.mean(losses[-25:]))}
    json.dump(result, open(out / "result.json", "w"), indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
