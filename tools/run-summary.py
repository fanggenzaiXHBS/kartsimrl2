#!/usr/bin/env python3
"""One screen per run: what it was, how it went, where it stands.

Reads a run directory written by kartrl.train (metrics.jsonl, status.json,
config.json, episodes-train.jsonl) and prints the facts needed to decide what
to do next: the best result and whether it is the benchmark race, the
evaluation history with every accept / rollback and its reason, the plateau
verdict, why and where training episodes end, and how the optimisation numbers
moved. With --sectors it also compares the benchmark race's 100 m sectors
between the first and the best evaluation, which is where a gain came from.

usage:
  .venv/bin/python tools/run-summary.py runs/<name> [--evals 12] [--sectors]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        with open(path, "r", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return rows


def fmt(value, width=8, digits=0):
    if value is None:
        return "-".rjust(width)
    if isinstance(value, float) and digits:
        return f"{value:.{digits}f}".rjust(width)
    return str(value).rjust(width)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--evals", type=int, default=12)
    parser.add_argument("--sectors", action="store_true")
    args = parser.parse_args()
    run = Path(args.run_dir)
    if not (run / "metrics.jsonl").exists():
        print(f"{run}: no metrics.jsonl", file=sys.stderr)
        return 2

    metrics = read_jsonl(run / "metrics.jsonl")
    updates = [r for r in metrics if r.get("type") == "update"]
    evals = [r for r in metrics if r.get("type") == "eval"]
    events = [r for r in metrics if r.get("type") in ("accept", "rollback")]
    try:
        status = json.loads((run / "status.json").read_text())
    except (OSError, json.JSONDecodeError):
        status = {}
    try:
        config = json.loads((run / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        config = {}

    print(f"== {run.name}")
    command = config.get("command", [])
    init = command[command.index("--init") + 1] if "--init" in command else None
    code = (config.get("codeHash") or {}).get("sha256")
    print(f"   init {init}  decision {config.get('decisionMs')} ms  lr {config.get('lr')}->{config.get('lrEnd')}"
          f"  entropy {config.get('entropy')}->{config.get('entropyEnd')}  rollout {config.get('rollout')}"
          f"  envs {config.get('workers')}x{config.get('envsPerWorker')}  code {code}")
    spawn = {k: v for k, v in (config.get("env") or {}).items() if k.startswith("KART_SPAWN")}
    print(f"   spawn {spawn}")
    if updates:
        print(f"   updates {len(updates)}  last update {updates[-1].get('update')}  elapsed {status.get('elapsedSec', 0) / 60:.0f} min")

    plateau = status.get("plateau") or {}
    print(f"   best: fastest clean race {status.get('bestFinishMs')} ms, mean {status.get('bestMeanMs')} ms"
          f" (clean {plateau.get('bestCleanMeanMs')}), exported {status.get('bestExport')}")
    if plateau:
        accepts = plateau.get("accepts", 0)
        since = plateau.get("evalsSinceAccept", 0)
        # The status verdict calls a run with no accept yet "improving"; say
        # what it is.
        verdict = ("starting" if accepts == 0 and since < 4
                   else "improving" if accepts > 0 and since < 4 else "plateau")
        print(f"   plateau: {verdict}  evals {plateau.get('evals')}, accepts {accepts},"
              f" rejects {plateau.get('rejects')}, last accept at update {plateau.get('lastAcceptUpdate')},"
              f" {plateau.get('updatesSinceAccept')} updates / {since} evals since")

    if evals:
        by_update = {}
        for event in events:
            by_update.setdefault(event.get("update"), []).append(event)
        print("   eval  update     mean    clean  benchmark  walls  noisy  outcome")
        for row in evals[-args.evals:]:
            outcome = []
            for event in by_update.get(row.get("update"), []):
                if event["type"] == "accept":
                    outcome.append(f"ACCEPT (was {event.get('previousMeanMs')})")
                else:
                    outcome.append("rollback: " + ",".join(event.get("reasons", [])))
            print(f"        {fmt(row.get('update'), 6)} {fmt(row.get('meanMs'), 8)} {fmt(row.get('cleanMeanMs'), 8)}"
                  f" {fmt(row.get('finishMs'), 10)} {fmt(row.get('wallTicks'), 6)}"
                  f" {fmt(str(row.get('noisyFinished', '-')) + '/' + str(row.get('noisyEpisodes', '-')), 6)}  {'; '.join(outcome)}")

    if updates:
        first, last = updates[0], updates[-1]
        def dyn(row):
            heads = row.get("entropy_heads") or []
            return (f"u{row.get('update')}: entropy {fmt(row.get('entropy'), 6, 3)} heads {heads}"
                    f" EV {fmt(row.get('explainedVariance'), 6, 3)} KL {fmt(row.get('approx_kl'), 7, 5)}"
                    f" grad {fmt(row.get('gradNorm'), 8, 1)} clip {fmt(row.get('clip_frac'), 6, 4)}"
                    f" return {fmt(row.get('meanReturn'), 7)}")
        print("   optimisation first " + dyn(first))
        print("   optimisation last  " + dyn(last))

    episodes = read_jsonl(run / "episodes-train.jsonl")
    if episodes:
        print(f"   training episodes {len(episodes)}")
        for kind in ("start", "mid"):
            group = [e for e in episodes if (e.get("spawn") or {}).get("kind") == kind]
            if not group:
                continue
            finished = [e for e in group if e.get("finished")]
            failed = [e for e in group if e.get("failed")]
            text = (f"      {kind:5s} n={len(group)} finished {len(finished)} failed {len(failed)}"
                    f" mean distance {sum(e.get('distance', 0) for e in group) / len(group):.0f} m")
            if finished:
                text += f" mean finish {sum(e['finishMs'] for e in finished) / len(finished):.0f} ms"
            print(text)
        reasons = Counter(e.get("failReason") for e in episodes if e.get("failed"))
        where = Counter(int(e.get("endS", 0) // 100) * 100 for e in episodes if e.get("failed"))
        print(f"      fail reasons {dict(reasons)}")
        print(f"      fail positions (lap-local s): {where.most_common(6)}")
        print(f"      minis per episode {sum(e.get('minis', 0) for e in episodes) / len(episodes):.1f},"
              f" nitro uses {sum(e.get('boostUses', 0) for e in episodes) / len(episodes):.1f}")

    if args.sectors and evals:
        def benchmark(row):
            return row.get("benchmark") or {}
        first, last = benchmark(evals[0]), benchmark(evals[-1])
        best_eval = min(evals, key=lambda r: r.get("meanMs", 1e12))
        best_b = benchmark(best_eval)
        if first.get("sectorMs") and best_b.get("sectorMs"):
            lap = len(first["sectorMs"]) // 2
            print(f"   benchmark sectors, first eval ({first.get('finishMs')} ms) -> best-mean eval"
                  f" (update {best_eval.get('update')}, {best_b.get('finishMs')} ms):")
            deltas = []
            for i, (a, b) in enumerate(zip(first["sectorMs"], best_b["sectorMs"])):
                deltas.append((b - a, i, a, b))
            for delta, i, a, b in sorted(deltas)[:6]:
                print(f"      lap {i // lap + 1} s{i % lap * 100:4d}: {a:5d} -> {b:5d} ms ({delta:+d})")
            print("      regressions:")
            for delta, i, a, b in sorted(deltas, reverse=True)[:4]:
                print(f"      lap {i // lap + 1} s{i % lap * 100:4d}: {a:5d} -> {b:5d} ms ({delta:+d})")
        else:
            print("   (no benchmark sector telemetry in this run's eval rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
