#!/usr/bin/env python3
"""Build a per-position spawn speed profile from our own policy telemetry.

Mid-track spawns need a plausible speed for the point of the lap they start
at. The native route distance stalls at the route-compression gaps, so the
profile is indexed by route s (metres within a lap) and filled by
interpolation where a bin has no samples.

usage:
  python3 tools/speed-profile.py data/telemetry/<own-best>.jsonl \
      data/speed-profile.json [--step 10] [--lap-length 3454.9723]
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("out")
    ap.add_argument("--step", type=float, default=10.0)
    ap.add_argument("--lap-length", type=float, default=3454.9723254442215)
    args = ap.parse_args()

    bins = int(args.lap_length / args.step)
    total = [0.0] * bins
    count = [0] * bins
    with open(args.trace) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            lap = int(row.get("lap", 0))
            if lap < 1 or lap > 2:
                continue
            local = float(row["s"]) - (lap - 1) * args.lap_length
            if local < 0 or local >= args.lap_length:
                continue
            index = min(bins - 1, int(local / args.step))
            total[index] += float(row["speed"]) / 3.6
            count[index] += 1

    speeds = [total[i] / count[i] if count[i] else None for i in range(bins)]
    known = [i for i in range(bins) if speeds[i] is not None]
    if not known:
        raise SystemExit("no samples in trace")
    # Fill empty bins from the nearest known bin (gap stalls leave holes).
    for i in range(bins):
        if speeds[i] is None:
            nearest = min(known, key=lambda k: min(abs(k - i), bins - abs(k - i)))
            speeds[i] = speeds[nearest]
    # Light smoothing (3-bin mean) keeps the profile from encoding one run's noise.
    smooth = []
    for i in range(bins):
        a, b, c = speeds[(i - 1) % bins], speeds[i], speeds[(i + 1) % bins]
        smooth.append(round((a + 2 * b + c) / 4, 2))

    payload = {
        "source": args.trace,
        "step": args.step,
        "lapLength": args.lap_length,
        "speeds": smooth,
        "minSpeed": min(smooth),
        "maxSpeed": max(smooth),
        "emptyBins": bins - len(known),
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle)
    print(f"wrote {args.out}: {bins} bins, {payload['minSpeed']:.1f}-"
          f"{payload['maxSpeed']:.1f} m/s, {payload['emptyBins']} filled bins")


if __name__ == "__main__":
    main()
