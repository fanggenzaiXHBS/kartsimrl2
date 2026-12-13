#!/usr/bin/env python3
"""Sector report for trace-actions.mjs telemetry.

usage:
  python3 tools/sector-report.py data/telemetry/best.jsonl [other.jsonl] \
      [--sectors 20] [--lap-length 3454.97]

Prints per-sector time, mean/min speed, drift fraction, boost counts and
(if a second trace is given) the delta vs that reference, sorted by the
largest time loss or gain.
"""
import argparse
import json
import sys
from collections import defaultdict


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sector_stats(rows, lap_length, sectors):
    # Infer the decision interval from the trace itself so 16 ms and 32 ms
    # telemetry are both handled without a hard-coded constant.
    dt = ((rows[1]["t"] - rows[0]["t"]) / 1000.0) if len(rows) > 1 else 0.032
    stats = defaultdict(lambda: {
        "n": 0, "t": 0.0, "ds": 0.0, "speed_sum": 0.0, "speed_min": 1e9,
        "speed_max": 0.0, "drift": 0, "nitro": 0, "instant": 0, "mini": 0,
        "conv": 0, "wall": 0, "lat": 0.0, "slip": 0.0, "laps": set(),
    })
    for r in rows:
        lap = int(r.get("lap", 0))
        if lap < 1 or lap > 2:
            continue
        local = float(r["s"]) - (lap - 1) * lap_length
        if local < 0 or local >= lap_length:
            continue
        idx = min(sectors - 1, int(local / lap_length * sectors))
        g = stats[idx]
        g["n"] += 1
        g["t"] += dt
        g["ds"] += float(r.get("ds", 0.0))
        sp = float(r.get("speed", 0.0))
        g["speed_sum"] += sp
        g["speed_min"] = min(g["speed_min"], sp)
        g["speed_max"] = max(g["speed_max"], sp)
        g["drift"] += int(r.get("drift", 0))
        g["nitro"] += int(r.get("nitroUse", 0))
        g["instant"] += int(r.get("instantStart", 0))
        g["mini"] += int(r.get("miniBoost", 0))
        g["conv"] += int(r.get("converted", 0))
        g["wall"] += int(r.get("wallHit", 0))
        g["lat"] += abs(float(r.get("lateral", 0.0)))
        import math
        g["slip"] += abs(math.degrees(math.atan2(float(r.get("slipSin", 0.0)), float(r.get("slipCos", 1.0)))))
        g["laps"].add(lap)
    out = {}
    for idx, g in stats.items():
        if not g["n"]:
            continue
        out[idx] = {
            "sector": idx,
            "from_m": round(idx * lap_length / sectors, 1),
            "to_m": round((idx + 1) * lap_length / sectors, 1),
            "time_s": round(g["t"], 3),
            "mean_speed": round(g["speed_sum"] / g["n"], 1),
            "route_speed": round((g["ds"] / g["t"]) * 3.6, 1) if g["t"] else 0.0,
            "progress_eff": round((g["ds"] / g["t"]) * 3.6 / max(1e-6, g["speed_sum"] / g["n"]), 3) if g["t"] else 0.0,
            "min_speed": round(g["speed_min"], 1),
            "max_speed": round(g["speed_max"], 1),
            "drift_frac": round(g["drift"] / g["n"], 3),
            "nitro_uses": g["nitro"],
            "instant_starts": g["instant"],
            "mini_boosts": g["mini"],
            "conversions": g["conv"],
            "wall_ticks": g["wall"],
            "mean_abs_lateral": round(g["lat"] / g["n"], 2),
            "mean_abs_slip_deg": round(g["slip"] / g["n"], 1),
            "decisions": g["n"],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("reference", nargs="?")
    ap.add_argument("--sectors", type=int, default=20)
    ap.add_argument("--lap-length", type=float, default=3454.97)
    args = ap.parse_args()
    a = sector_stats(load(args.trace), args.lap_length, args.sectors)
    b = sector_stats(load(args.reference), args.lap_length, args.sectors) if args.reference else None
    print(f"{'sec':>3} {'range_m':>15} {'time':>7} {'disp':>7} {'route':>7} {'eff':>5} {'min':>7} {'drift':>6} "
          f"{'nitro':>5} {'inst':>4} {'mini':>4} {'wall':>4} {'|lat|':>6} {'slip':>6}", end="")
    if b is not None:
        print(f" {'dTime':>7} {'dMean':>7}", end="")
    print()
    for idx in sorted(a):
        g = a[idx]
        line = (f"{idx:3d} {g['from_m']:7.1f}-{g['to_m']:7.1f} {g['time_s']:7.2f} "
                f"{g['mean_speed']:7.1f} {g['route_speed']:7.1f} {g['progress_eff']:5.2f} {g['min_speed']:7.1f} {g['drift_frac']:6.2f} "
                f"{g['nitro_uses']:5d} {g['instant_starts']:4d} {g['mini_boosts']:4d} "
                f"{g['wall_ticks']:4d} {g['mean_abs_lateral']:6.2f} {g['mean_abs_slip_deg']:6.1f}")
        if b is not None:
            h = b.get(idx)
            if h:
                line += f" {g['time_s'] - h['time_s']:+7.2f} {g['mean_speed'] - h['mean_speed']:+7.1f}"
            else:
                line += f" {'':>7} {'':>7}"
        print(line)
    if b is not None:
        total_a = sum(g["time_s"] for g in a.values())
        total_b = sum(g["time_s"] for g in b.values())
        print(f"\ntotal sector time: {total_a:.2f}s vs {total_b:.2f}s "
              f"(delta {total_a - total_b:+.2f}s)")


if __name__ == "__main__":
    sys.exit(main())
