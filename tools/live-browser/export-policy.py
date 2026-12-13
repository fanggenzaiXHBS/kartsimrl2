#!/usr/bin/env python3
"""Export the deterministic actor and observation normalisation from a checkpoint.

usage:
  .venv/bin/python tools/live-browser/export-policy.py runs/final-eval/best.pt /tmp/kartsim_policy.json

The browser page only needs the actor (no critic) and the RunningMeanStd used
for observation normalisation.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="best.pt / ckpt.pt")
    parser.add_argument("output", help="output JSON path")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor = checkpoint["model"]["actor"]
    rms = checkpoint["rms"]
    payload = {
        "actor": {
            key: value.detach().cpu().numpy().astype(np.float32).tolist()
            for key, value in actor.items()
        },
        "rms": {
            "mean": np.asarray(rms["mean"], dtype=np.float64).tolist(),
            "var": np.asarray(rms["var"], dtype=np.float64).tolist(),
            "count": float(rms["count"]),
        },
    }
    # A residual policy (python/kartrl/residual.py) is a second branch whose
    # logits are added to the actor's; it is optional.
    residual = checkpoint.get("residual")
    if residual:
        payload["residual"] = {
            key: value.detach().cpu().numpy().astype(np.float32).tolist()
            for key, value in residual["state"].items()
        }
        payload["residual_bump_threshold"] = float(residual.get("bump_threshold", 1.0))
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    print(f"wrote {args.output} ({len(payload['actor'])} tensors, obs dim {len(payload['rms']['mean'])}"
          + (", with residual" if residual else "") + ")")


if __name__ == "__main__":
    main()
