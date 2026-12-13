"""Dump the actor and observation normaliser of a checkpoint as JSON.

The output is what tools/policy-js.mjs (and through it overlay-eval.mjs,
noise-eval.mjs, tools/eval-variants.sh) loads: {"actor": {...}, "rms": {...}}.
Diagnostic aid only; it never feeds training.

usage:
  PYTHONPATH="$PWD/python" .venv/bin/python tools/export-policy.py \
    runs/<run>/best.pt /tmp/policy.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from kartrl.model import expand_obs_state_dict
from kartrl.protocol import OBS_DIM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    args = parser.parse_args()
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = data.get("model", data)
    actor = state["actor"]
    if int(actor["trunk.0.weight"].shape[1]) < OBS_DIM:
        actor = expand_obs_state_dict(actor, OBS_DIM, "trunk")
    rms = data["rms"]
    payload = {
        "actor": {name: tensor.detach().cpu().tolist() for name, tensor in actor.items()},
        "rms": {name: (tensor.tolist() if hasattr(tensor, "tolist") else tensor)
                for name, tensor in rms.items()},
    }
    Path(args.out).write_text(json.dumps(payload))
    meta = data.get("meta") or {}
    print(json.dumps({"out": args.out, "tensors": len(payload["actor"]),
                      "obsDim": len(payload["rms"]["mean"]),
                      "meanMs": meta.get("meanMs"), "benchmarkMs": meta.get("benchmarkMs")}))


if __name__ == "__main__":
    main()
