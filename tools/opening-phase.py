"""Phase-conditioned BC for the benchmark opening (obs + step index -> action).

The benchmark opening is an open-loop key sequence: the same car pose needs
different actions at different phases.  A plain state->action BC cannot resolve
that; this module adds the normalized step index as an input and learns the
4 s opening.  Diagnostic only; the final policy is still a network.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "python"))
from kartrl.pool import WorkerPool  # noqa: E402
from kartrl.train import Trainer, parse_args  # noqa: E402

ACTION_DIMS = (4, 3, 2, 2, 2)

class PhaseActor(nn.Module):
    def __init__(self, obs_dim=88, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + 1, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU())
        self.heads = nn.ModuleList([nn.Linear(hidden, s) for s in ACTION_DIMS])
    def forward(self, x):
        h = self.net(x)
        return [head(h) for head in self.heads]

def masked_ce(logits, actions, masks):
    loss = 0.0; start = 0
    for h, size in enumerate(ACTION_DIMS):
        m = masks[:, start:start + size]
        loss = loss + F.cross_entropy(logits[h].masked_fill(~m, -1e9), actions[:, h])
        start += size
    return loss / len(ACTION_DIMS)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(RL_ROOT / "runs/opening-bc-20261212/opening.npz"))
    ap.add_argument("--out", default=str(RL_ROOT / "runs/opening-phase-20261212"))
    ap.add_argument("--init", default=str(RL_ROOT / "runs/es6b-20261212/best.pt"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=9191)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = np.load(args.data)
    obs = d["obs"].astype(np.float32); acts = d["actions"].astype(np.int64); masks = d["masks"].astype(bool)
    n = len(obs); phase = np.arange(n, dtype=np.float32)[:, None] / n
    X = torch.as_tensor(np.concatenate([obs, phase], axis=1))
    A = torch.as_tensor(acts); M = torch.as_tensor(masks)
    torch.manual_seed(args.seed)
    model = PhaseActor(obs.shape[1], 128)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses = []
    for step in range(args.steps):
        idx = torch.randint(0, n, (args.batch,))
        opt.zero_grad()
        loss = masked_ce(model(X[idx]), A[idx], M[idx])
        loss.backward(); opt.step(); losses.append(float(loss))
        if (step + 1) % 100 == 0:
            print(f"[phase] step {step+1} loss {np.mean(losses[-100:]):.4f}", flush=True)
    torch.save({"model": model.state_dict(), "obs_dim": obs.shape[1], "n": n},
               out / "module.pt")
    # closed-loop 4 s with the phase module
    base = ["--stage", "3", "--decision-ms", "16", "--time-cost-per-second", "10",
            "--actor-hidden", "512", "--no-export", "--init", args.init,
            "--seed", "9191", "--run-dir", str(out / "trainer")]
    trainer = Trainer(parse_args(base))
    pool = WorkerPool(workers=1, envs_per_worker=1, seed=919100, gauge_bonus=False, log_name="opening-phase")
    spawn = {"kind": "start", "s": 0.0, "lane": 0.0, "speed": 0.0, "nitro": 0,
             "instant": 0.0, "gauge": 0.0, "lap": 0, "startWindow": True, "startSlot": 0}
    b = pool.reset_one(0, 3, 919100, spawn)
    model.eval(); rows = []
    for i in range(n):
        x = torch.as_tensor(np.concatenate([b.obs[0], np.array([i / n], dtype=np.float32)])[None], dtype=torch.float32)
        with torch.no_grad():
            logits = model(x)
            a = np.array([int(logit.masked_fill(~torch.as_tensor(b.mask[0][sum(ACTION_DIMS[:h]):sum(ACTION_DIMS[:h+1])])[None], -1e9).argmax(1)) for h, logit in enumerate(logits)], dtype=np.int64).reshape(1, 5)
        rows.append({"i": i, "t": i*16, "s": float(b.distance[0]), "speed": float(b.speed[0]),
                     "gauge": float(b.obs[0][14]), "a": [int(x) for x in a[0]]})
        b = pool.step(a)
    hand = {"s": float(b.distance[0]), "speed": float(b.speed[0]), "gauge": float(b.obs[0][14]),
            "boost_uses": int(b.boost_uses[0])}
    # handover to the base policy
    steps = n; done = bool(b.done[0])
    while not done and steps < 15000:
        obsn = trainer.rms.normalize(b.obs)
        a = trainer.policy.greedy_actions(obsn, mask=b.mask)
        b = pool.step(a); steps += 1; done = bool(b.done[0])
    hybrid = {"finished": bool(b.finished[0]), "finish_ms": int(b.finish_ms[0]) if bool(b.finished[0]) else None,
              "boost_uses": int(b.boost_uses[0]), "instant_uses": int(b.instant_uses[0]),
              "gauge_wasted": float(b.gauge_wasted[0]), "walls": int(b.wall_ticks[0])}
    pool.close()
    result = {"module_loss": float(np.mean(losses[-100:])), "handover": hand, "hybrid": hybrid}
    json.dump(result, open(out / "result.json", "w"), indent=2)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
