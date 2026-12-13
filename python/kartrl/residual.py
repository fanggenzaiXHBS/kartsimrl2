"""Residual policy: a small network that corrects a few decisions of a frozen policy.

`tools/residual-lab.mjs` finds, from the policy's own race, a few zones where
overriding one or two keys gets the kart to the next checkpoint faster. The
decisions it changes are ones the policy is very confident about (logit gaps
of tens to hundreds), and they sit right next to decisions that must not
change. Fine-tuning the policy's own weights to flip them breaks the
neighbours: the update has to move a logit by a hundred at one state and
leave the next state alone.

The residual network sidesteps that. It is a second, small MLP that reads the
same observation and, per head, gates the policy's logits and adds a
correction:

    combined_h = clamp(1 + gate_h(obs), 0, 1) * policy_h(obs) + correction_h(obs)

The gate is what makes this well conditioned. Where the policy is left alone
the gate stays open and the correction stays at zero, so the combined policy
is exactly the original one. Inside a zone the gate of the changed head can
close, which removes the policy's confident logit without having to cancel it
with an equally large one; a correction of order one then decides. The
original weights are never touched.

The result is still a pure neural-network policy: two branches, no rules and
no lookup tables. `tools/live-browser/export-policy.py` exports both branches
and `tools/policy-js.mjs` evaluates them.

usage:
  PYTHONPATH=python .venv/bin/python -m kartrl.residual \
      --init runs/<run>/best.pt --data anchors.json zone1.json ... --out runs/<run>/residual.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .model import ActorCritic, RunningMeanStd
from .protocol import ACTION_DIMS


# The residual acts only where a per-head "bump" exceeds this threshold. Below
# it the gate is exactly open and the correction exactly zero, so the combined
# policy is bit-for-bit the original one; that matters because the policy has
# a few hundred near-tie decisions that any nonzero correction would flip.
BUMP_THRESHOLD = 1.0


class Residual(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128, action_dims=ACTION_DIMS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.gate = nn.Linear(hidden, len(action_dims))
        self.heads = nn.ModuleList([nn.Linear(hidden, size) for size in action_dims])
        for layer in [self.gate, *self.heads]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        # Start just above the threshold: the bump is then active everywhere
        # with a gradient, and training pushes it below the threshold wherever
        # the policy is left alone. A positive scale never changes an argmax,
        # and the correction starts at zero.
        nn.init.constant_(self.gate.bias, BUMP_THRESHOLD + 0.1)

    def forward(self, obs: torch.Tensor, base_logits):
        features = self.net(obs)
        bump = torch.relu(self.gate(features) - BUMP_THRESHOLD)
        gate = torch.clamp(1.0 - bump, 0.0, 1.0)
        corrections = [bump[:, head:head + 1] * self.heads[head](features)
                       for head in range(len(self.heads))]
        combined = [gate[:, head:head + 1] * base_logits[head] + corrections[head]
                    for head in range(len(self.heads))]
        return combined, bump, corrections


def load_data(paths):
    """Observations and labels, with anchor samples inside a zone dropped.

    A file with "zones" is lab data: its labels are the improved controller's
    keys. Any other file is an anchor (the policy's own race): its samples
    inside a zone are dropped, because there the anchor says "the policy
    pressed" exactly where the zone says "do not press".
    """
    obs, actions = [], []
    payloads = []
    zones = []
    for path in paths:
        with open(path) as handle:
            payload = json.load(handle)
        if payload.get("data"):
            payloads.append(payload)
        for zone in payload.get("zones") or []:
            zones.append((int(payload.get("lap", 1)), float(zone["from"]), float(zone["to"])))
    for payload in payloads:
        data = payload["data"]
        raw = np.asarray(data["obs"], dtype=np.float32)
        keys = np.asarray(data["actions"], dtype=np.int64)
        mask = np.zeros(len(raw), dtype=bool)
        if zones and not payload.get("zones") and "s" in data and "lap" in data:
            lap = np.asarray(data["lap"])
            s = np.asarray(data["s"])
            for zone_lap, lo, hi in zones:
                # A zone is a stretch of road, so its anchors are dropped on
                # every lap: the residual cannot tell the laps apart from the
                # observation alone, and it is allowed to act in all of them.
                mask |= (s >= lo) & (s < hi)
                if zone_lap == 0:
                    # The start segment spans the line: lap 0 has negative s
                    # there, the same road is the first metres of lap 1.
                    mask |= (lap == 0) & (s < 0.0) & (s >= lo) & (s < min(hi, 0.0))
        keep = ~mask
        obs.append(raw[keep])
        actions.append(keys[keep])
    if not obs:
        raise SystemExit("no imitation data found")
    return np.concatenate(obs), np.concatenate(actions)


def gaps(logit, target):
    other = logit.clone()
    other.scatter_(1, target.unsqueeze(1), float("-inf"))
    return logit.gather(1, target.unsqueeze(1)).squeeze(1) - other.max(dim=1).values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", required=True)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--changed-margin", type=float, default=1.0)
    parser.add_argument("--anchor-margin", type=float, default=0.5)
    parser.add_argument("--anchor-weight", type=float, default=50.0)
    parser.add_argument("--quiet", type=float, default=0.02,
                        help="weight of (correction^2 + closed gate^2) on unchanged decisions")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--allow-flips", action="store_true",
                        help="keep the best epoch even if it flips a few unchanged decisions "
                             "(the race evaluation decides whether that is acceptable)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.init, map_location="cpu", weights_only=False)
    actor_state = checkpoint["model"]["actor"]
    hidden, obs_dim = actor_state["trunk.0.weight"].shape
    critic_state = checkpoint["model"].get("critic", {})
    critic_hidden = int(critic_state["net.0.weight"].shape[0]) if "net.0.weight" in critic_state else hidden
    policy = ActorCritic(obs_dim=obs_dim, hidden=hidden, actor_hidden=hidden, critic_hidden=critic_hidden)
    policy.load_state_dict(checkpoint["model"])
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    rms = RunningMeanStd(obs_dim)
    rms.load_state_dict(checkpoint["rms"])

    raw_obs, actions = load_data(args.data)
    obs = torch.as_tensor(rms.normalize(raw_obs), dtype=torch.float32)
    targets = torch.as_tensor(actions, dtype=torch.long)
    n = len(obs)
    heads = len(ACTION_DIMS)
    with torch.no_grad():
        base_logits = policy.actor(obs)
        before = torch.stack([logit.argmax(dim=-1) for logit in base_logits], dim=-1)
    changed = before != targets
    n_changed = int(changed.sum())
    print(f"[residual] {n} samples from {len(args.data)} files; per head "
          + ", ".join(f"{head}: {int(changed[:, head].sum())}" for head in range(heads))
          + f" changed decisions ({n_changed} in total)")
    if n_changed == 0:
        raise SystemExit("nothing to imitate: every label is the policy's own choice")
    with torch.no_grad():
        base_gap = torch.stack([gaps(base_logits[head], targets[:, head]) for head in range(heads)], dim=-1)
    print(f"[residual] policy margin of the changed decisions: median "
          f"{float(base_gap[changed].median()):.1f}, worst {float(base_gap[changed].min()):.1f}")

    residual = Residual(obs_dim, args.hidden)
    optimizer = torch.optim.Adam(residual.parameters(), lr=args.lr)

    def measure():
        residual.eval()
        after = []
        with torch.no_grad():
            for start in range(0, n, 8192):
                index = slice(start, start + 8192)
                combined, _, _ = residual(obs[index], [logit[index] for logit in base_logits])
                after.append(torch.stack([logit.argmax(dim=-1) for logit in combined], dim=-1))
        hit = torch.cat(after) == targets
        return float(hit[changed].float().mean()), int((~hit[~changed]).sum())

    best_state = None
    best_changed = -1.0
    best_broken = 0
    generator = torch.Generator().manual_seed(args.seed)
    scale = n / args.batch
    for epoch in range(1, args.epochs + 1):
        residual.train()
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, args.batch):
            index = order[start:start + args.batch]
            combined, bump, corrections = residual(obs[index], [logit[index] for logit in base_logits])
            loss = torch.zeros(())
            for head in range(heads):
                gap = gaps(combined[head], targets[index, head])
                is_changed = changed[index, head]
                loss = loss + torch.relu(args.changed_margin - gap)[is_changed].sum()
                loss = loss + args.anchor_weight * torch.relu(args.anchor_margin - gap)[~is_changed].sum()
                # Keep the residual quiet wherever the policy is left alone:
                # push the bump below the threshold (so it is exactly zero
                # there, with a margin) and keep the correction small.
                alone = ~is_changed
                loss = loss + args.quiet * (
                    (torch.relu(bump[:, head] + 0.2)[alone] ** 2).sum()
                    + (corrections[head][alone] ** 2).sum())
            optimizer.zero_grad()
            (loss * scale).backward()
            optimizer.step()
        if epoch % 25 == 0 or epoch == args.epochs:
            changed_ok, broken = measure()
            print(f"[residual] epoch {epoch}: changed matched {changed_ok:.3f}, "
                  f"unchanged decisions flipped {broken}")
            if broken == 0 and changed_ok > best_changed:
                best_changed, best_broken = changed_ok, 0
                best_state = {k: v.detach().clone() for k, v in residual.state_dict().items()}
            elif args.allow_flips and broken > 0 and changed_ok >= 0.8 and \
                    (best_state is None or broken < best_broken):
                best_changed, best_broken = changed_ok, broken
                best_state = {k: v.detach().clone() for k, v in residual.state_dict().items()}
            if broken == 0 and changed_ok >= 0.999:
                break

    if best_state is not None:
        residual.load_state_dict(best_state)
        print(f"[residual] kept an epoch with {best_broken} flipped unchanged decisions: "
              f"changed matched {best_changed:.3f}")
        residual.eval()
        with torch.no_grad():
            combined, bump, corrections = residual(obs, base_logits)
            after = torch.stack([logit.argmax(dim=-1) for logit in combined], dim=-1)
        flipped = (~changed) & (after != targets)
        active = bump > 0
        print(f"[residual] residual active on {int(active.sum())} of {n * heads} decisions "
              f"({int((active & changed).sum())} changed, {int((active & ~changed).sum())} unchanged); "
              f"flipped unchanged decisions {int(flipped.sum())}")
        if flipped.any():
            margins = base_gap[flipped].numpy()
            print(f"[residual] the policy's own margin at the flipped decisions: "
                  f"median {np.median(margins):.2f}, 90% {np.percentile(margins, 90):.2f}, "
                  f"max {margins.max():.2f}")
    else:
        residual = Residual(obs_dim, args.hidden)
        print("[residual] no epoch left every unchanged decision intact; writing a zero residual")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": checkpoint["model"],
        "optimizer": checkpoint.get("optimizer"),
        "rms": checkpoint["rms"],
        "residual": {"state": residual.state_dict(), "hidden": args.hidden, "obs_dim": obs_dim,
                     "bump_threshold": BUMP_THRESHOLD},
        "residual_fit": {"init": str(args.init), "samples": n, "changed": n_changed,
                         "changed_matched": best_changed, "flipped": best_broken},
    }, out)
    print(f"[residual] wrote {out}")


if __name__ == "__main__":
    main()
