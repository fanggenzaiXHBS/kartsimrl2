"""Paired comparison of two or more tools/eval-paired.py result files.

Every checkpoint is run on the same variants (identical slot and forced
steering), so the per-variant differences are paired: the variant-to-variant
spread (hundreds of ms) cancels and what is left is the policy difference
plus trajectory noise. Reports the mean paired difference against the first
file with a bootstrap 95% interval over variants.

usage: .venv/bin/python tools/eval-compare.py a.json b.json [c.json ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np


def load(path):
    with open(path) as handle:
        return json.load(handle)


def main():
    paths = sys.argv[1:]
    if len(paths) < 2:
        raise SystemExit("usage: eval-compare.py a.json b.json [c.json ...]")
    runs = [load(p) for p in paths]
    base = runs[0]
    variants = [(r["slot"], tuple(map(tuple, r["pattern"]))) for r in base["rows"]]
    for run in runs[1:]:
        if run["set"] != base["set"]:
            raise SystemExit(f"variant set mismatch: {run['set']} vs {base['set']}")
        other = [(r["slot"], tuple(map(tuple, r["pattern"]))) for r in run["rows"]]
        if other != variants:
            raise SystemExit("variant order mismatch")
    print(f"set {base['set']}: {base['episodes']} variants, "
          f"{base['distinctRaces']} distinct races in {paths[0]}")
    b = np.array([r["scoredMs"] for r in base["rows"]], dtype=np.float64)
    print(f"{'file':<34} {'mean':>9} {'sd':>7} {'walls':>5} {'fin':>4} "
          f"{'d(mean)':>9} {'95% CI':>21} {'win/lose':>9}")
    print(f"{paths[0][-34:]:<34} {b.mean():>9.1f} {b.std():>7.1f} "
          f"{base['walls']:>5} {base['finished']:>4}")
    rng = np.random.default_rng(12345)
    n = len(b)
    for path, run in zip(paths[1:], runs[1:]):
        x = np.array([r["scoredMs"] for r in run["rows"]], dtype=np.float64)
        d = x - b
        idx = rng.integers(0, n, size=(20000, n))
        boot = d[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        wins = int((d < 0).sum())
        losses = int((d > 0).sum())
        print(f"{path[-34:]:<34} {x.mean():>9.1f} {x.std():>7.1f} {run['walls']:>5} "
              f"{run['finished']:>4} {d.mean():>+9.1f} "
              f"{'[' + format(lo, '+.0f') + ', ' + format(hi, '+.0f') + ']':>21} "
              f"{str(wins) + '/' + str(losses):>9}")


if __name__ == "__main__":
    main()
