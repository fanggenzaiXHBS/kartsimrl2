#!/usr/bin/env python3
"""Watch relay runs and print only notable evaluation events.

usage: watch-runs.py <run-name> [<run-name> ...] --pid <pid> [<pid> ...]

Prints one line when a run's perturbed-start evaluation
  * beats the all-time reference (--reference, default 97317 ms mean),
  * beats that run's own best mean by more than 0.1 s,
  * has a DNF or a mean above --alarm (default 100500 ms),
and a heartbeat every --heartbeat seconds. Exits when no --pid is alive, or
right after the first notable event / heartbeat when --exit-on-event is set
(so a caller that runs it as a background job is woken up by that event).
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pid", type=int, nargs="+", required=True)
    ap.add_argument("--reference", type=float, default=97317.0)
    ap.add_argument("--alarm", type=float, default=100500.0)
    ap.add_argument("--heartbeat", type=float, default=1800.0)
    ap.add_argument("--exit-on-event", action="store_true")
    args = ap.parse_args()

    paths = {name: os.path.join(ROOT, "runs", name, "metrics.jsonl") for name in args.runs}
    offsets = {name: 0 for name in args.runs}
    best = {name: None for name in args.runs}
    updates = {name: 0 for name in args.runs}
    last_beat = time.time()

    # Catch up on what is already logged without reporting it.
    for name, path in paths.items():
        if not os.path.exists(path):
            continue
        with open(path) as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("type") == "eval":
                    mean = row.get("meanMs")
                    if mean is not None and (best[name] is None or mean < best[name]):
                        best[name] = mean
                else:
                    updates[name] = max(updates[name], int(row.get("update", 0)))
            offsets[name] = handle.tell()

    def alive():
        for pid in args.pid:
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                continue
        return False

    while alive():
        for name, path in paths.items():
            if not os.path.exists(path):
                continue
            with open(path) as handle:
                handle.seek(offsets[name])
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("type") == "eval":
                        mean = row.get("meanMs")
                        finished = row.get("nFinished")
                        note = None
                        if mean is not None and mean < args.reference:
                            note = "BEATS REFERENCE"
                        elif best[name] is not None and mean is not None and mean < best[name] - 100:
                            note = "new run best"
                        elif finished is not None and finished < 8 or (mean or 0) > args.alarm:
                            note = "TROUBLE"
                        if mean is not None and (best[name] is None or mean < best[name]):
                            best[name] = mean
                        if note:
                            print(f"{time.strftime('%H:%M')} {name} u{row.get('update')} "
                                  f"mean={mean} best={row.get('finishMs')} fin={finished}/8 "
                                  f"walls={row.get('wallTicks')} boost={row.get('boostUses')} "
                                  f"waste={row.get('gaugeWasted')} [{note}]", flush=True)
                            if args.exit_on_event:
                                return 0
                    else:
                        updates[name] = max(updates[name], int(row.get("update", 0)))
                offsets[name] = handle.tell()
        if time.time() - last_beat >= args.heartbeat:
            last_beat = time.time()
            summary = " | ".join(f"{name}: u{updates[name]} best_mean={best[name]}"
                                 for name in args.runs)
            print(f"{time.strftime('%H:%M')} heartbeat {summary}", flush=True)
            if args.exit_on_event:
                return 0
        time.sleep(30)
    print(f"{time.strftime('%H:%M')} all watched runs exited", flush=True)


if __name__ == "__main__":
    sys.exit(main())
