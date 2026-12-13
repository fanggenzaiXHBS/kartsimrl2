#!/usr/bin/env python3
"""Analyze a training run's current best export with the sector toolkit.

usage:
  python3 tools/analyze-run.py runs/<run-dir> [--reference data/telemetry/best_s2_01m41s92.jsonl]

If a best export is present, replays it through trace-actions.mjs, computes
sector stats, compares with the 1:41.920 reference, and appends a record to
data/telemetry/history.jsonl.
"""
import argparse
import importlib.util
import os
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF_PREFIX = ROOT / "data/telemetry/best_s2_01m41s92"


def load_sector_module():
    spec = importlib.util.spec_from_file_location("sector_report", ROOT / "tools/sector-report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_trace(actions_path: Path, prefix: Path, decision_ms: int = 32):
    summary_path = prefix.with_suffix(".summary.json")
    if summary_path.exists() and summary_path.stat().st_mtime >= actions_path.stat().st_mtime:
        return
    cmd = ["node", "--import", "./env/register-raw.mjs", "--import", "tsx",
           "tools/trace-actions.mjs", str(actions_path), str(prefix)]
    env = dict(os.environ, KART_DECISION_MS=str(decision_ms))
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--reference", default=str(REF_PREFIX))
    ap.add_argument("--sectors", type=int, default=20)
    ap.add_argument("--lap-length", type=float, default=3454.97)
    args = ap.parse_args()
    run_dir = ROOT / args.run_dir
    status = json.loads((run_dir / "status.json").read_text())
    best = status.get("bestExport") or ""
    if not best.endswith(".ksv"):
        print("no best export yet")
        return 1
    name = best[:-4]
    actions_path = ROOT / "exports" / f"{name}.actions.json"
    if not actions_path.exists():
        print(f"missing actions export: {actions_path}")
        return 1
    prefix = ROOT / "data/telemetry" / name
    config = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    decision_ms = int(config.get("decisionMs", 32))
    run_trace(actions_path, prefix, decision_ms)
    summary = json.loads(prefix.with_suffix(".summary.json").read_text())

    sr = load_sector_module()
    cur = sr.sector_stats(sr.load(str(prefix) + ".jsonl"), args.lap_length, args.sectors)
    ref_prefix = Path(args.reference)
    if not ref_prefix.with_suffix(".summary.json").exists():
        run_trace(ROOT / "exports/best_s2_01m41s92.actions.json", ref_prefix, 32)
    ref = sr.sector_stats(sr.load(str(ref_prefix) + ".jsonl"), args.lap_length, args.sectors)

    rows = []
    for idx in sorted(cur):
        g = cur[idx]
        h = ref.get(idx)
        rows.append({
            "sector": idx,
            "from_m": g["from_m"], "to_m": g["to_m"],
            "time_s": g["time_s"], "route_speed": g["route_speed"],
            "progress_eff": g["progress_eff"], "slip_deg": g["mean_abs_slip_deg"],
            "drift_frac": g["drift_frac"], "nitro": g["nitro_uses"],
            "instant": g["instant_starts"], "mini": g["mini_boosts"],
            "d_time": round(g["time_s"] - h["time_s"], 3) if h else None,
            "d_route_speed": round(g["route_speed"] - h["route_speed"], 1) if h else None,
        })
    losses = sorted([r for r in rows if r["d_time"] is not None],
                    key=lambda r: r["d_time"], reverse=True)[:5]
    gains = sorted([r for r in rows if r["d_time"] is not None],
                   key=lambda r: r["d_time"])[:5]
    total_cur = sum(g["time_s"] for g in cur.values())
    total_ref = sum(g["time_s"] for g in ref.values())
    record = {
        "run": str(run_dir.name),
        "best": name,
        "finishTimeMs": summary.get("finishTimeMs"),
        "lapSplits": summary.get("lapSplits"),
        "avgSpeed": summary.get("avgSpeed"),
        "fracOver270": summary.get("fracSpeedOver", {}).get("over270"),
        "nitroUses": summary.get("nitroUses"),
        "instantActivations": summary.get("instantActivations"),
        "miniBoosts": summary.get("miniBoosts"),
        "wallTicks": summary.get("wallTicks"),
        "sectorTime": round(total_cur, 3),
        "sectorTimeDelta": round(total_cur - total_ref, 3),
        "top_losses": losses,
        "top_gains": gains,
    }
    out = ROOT / "data/telemetry/history.jsonl"
    with out.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
