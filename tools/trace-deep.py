#!/usr/bin/env python3
"""Deep diagnostics for one trace-actions.mjs telemetry file.

usage: python3 tools/trace-deep.py data/telemetry/<name>.jsonl

Reports (own-policy telemetry only):
  * throttle releases while a boost was running (how much boost time they
    destroyed, and whether the mini boost was taken),
  * the drift-gauge economy per drift (charge, waste at commit, duration,
    mean lateral speed),
  * speed / time split by physics state,
  * instant-acceleration activations.
"""
import json
import math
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


def main():
    rows = load(sys.argv[1])
    dt = (rows[1]["t"] - rows[0]["t"]) / 1000.0
    n = len(rows)
    print(f"rows={n} dt={dt*1000:.0f}ms sim={n*dt:.2f}s")

    # ---- 1. throttle releases -------------------------------------------
    print("\n== throttle releases (action[1] != 0) ==")
    lost_dual = 0.0
    lost_nitro = 0.0
    lost_mini = 0.0
    releases = 0
    for i in range(1, n):
        r = rows[i]
        p = rows[i - 1]
        if r["action"][1] == 0:
            continue
        releases += 1
        st = p["physicsState"]
        rem = p["boostRemainingMs"]
        b50 = p["b50"]
        kind = {0: "grip", 1: "start", 2: "mini", 3: "nitro", 4: "team", 10: "dual"}.get(st, str(st))
        if st in (3, 4, 10, 1):
            if st == 10:
                lost_dual += rem
            elif st in (3, 4):
                lost_nitro += rem
            elif st == 1:
                lost_mini += rem
        if releases <= 40:
            print(f"  t={r['t']:6d} s={r['s']:8.1f} lap={r['lap']} state={kind:5s} rem={rem:7.1f} "
                  f"b50={b50:.3f} speed={r['speed']:6.1f} drift={r['drift']} thr={r['action'][1]}")
    print(f"  releases={releases} lost dual={lost_dual/1000:.2f}s nitro={lost_nitro/1000:.2f}s "
          f"start={lost_mini/1000:.2f}s")

    # ---- 2. gauge economy ------------------------------------------------
    print("\n== drift gauge economy ==")
    cap = rows[0]["gaugeMax"]
    total_gen = 0.0
    total_waste = 0.0
    total_commit = 0.0
    segments = []
    cur = None
    for i in range(1, n):
        r = rows[i]
        p = rows[i - 1]
        pend = r["pendingGauge"]
        comm = r["committedGauge"]
        ppend = p["pendingGauge"]
        pcomm = p["committedGauge"]
        conv = r["converted"]
        # charge generated this step = d(pending) when the window is open
        if r["driftWindow"] and pend > ppend and not r["driftStart"]:
            gen = pend - ppend
            total_gen += gen
            if cur is None:
                cur = {"t0": r["t"], "s0": r["s"], "gen": 0.0, "n": 0, "v2": 0.0,
                       "v": 0.0, "slip": 0.0}
            cur["gen"] += gen
            cur["n"] += 1
            cur["v2"] += (pend - ppend) / dt if dt else 0
            cur["v"] += r["speed"]
            cur["slip"] += abs(math.degrees(math.atan2(r["slipSin"], r["slipCos"])))
        # commit: pending drops to ~0 without a reset; measure waste
        if ppend > 1 and pend < ppend * 0.5:
            # committed rose by up to cap; anything above cap is lost
            gained = comm - pcomm if not conv else cap - pcomm
            if conv:
                gained = cap - pcomm
            waste = max(0.0, ppend - max(0.0, cap - pcomm))
            total_waste += waste
            total_commit += min(ppend, max(0.0, cap - pcomm))
            if cur is not None:
                cur["t1"] = r["t"]
                cur["waste"] = waste
                cur["commit"] = min(ppend, max(0.0, cap - pcomm))
                cur["s1"] = r["s"]
                segments.append(cur)
                cur = None
        if r["driftStart"]:
            cur = None
    print(f"  cap={cap:.0f} generated={total_gen/cap:.2f} slots committed={total_commit/cap:.2f} "
          f"wasted={total_waste/cap:.2f} slots ({100*total_waste/max(1e-9,total_gen):.1f}% of generated)")
    print("  per drift (window seconds, charge rate, generated slots, waste slots):")
    for seg in segments:
        dur = seg["n"] * dt
        if seg["gen"] < 0.02 * cap:
            continue
        print(f"    t={seg['t0']:6d} s={seg['s0']:8.1f}->{seg.get('s1',0):8.1f} dur={dur:5.2f}s "
              f"rate={seg['v2']/max(1,seg['n']):8.1f}/s speed={seg['v']/max(1,seg['n']):6.1f} "
              f"slip={seg['slip']/max(1,seg['n']):5.1f} gen={seg['gen']/cap:5.2f} "
              f"commit={seg.get('commit',0)/cap:5.2f} waste={seg.get('waste',0)/cap:5.2f}")

    # ---- 3. speed/time by state -----------------------------------------
    print("\n== time and speed by physics state ==")
    agg = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for r in rows:
        st = r["physicsState"]
        a = agg[st]
        a[0] += 1
        a[1] += r["speed"]
        a[2] += r["ds"] / dt * 3.6
        a[3] += 1 if r["drift"] else 0
    names = {0: "grip", 1: "start", 2: "mini", 3: "nitro", 4: "team", 10: "dual", 18: "s18"}
    for st in sorted(agg):
        a = agg[st]
        print(f"  {names.get(st,str(st)):6s} t={a[0]*dt:6.2f}s ({100*a[0]/n:5.1f}%) "
              f"disp={a[1]/a[0]:6.1f} route={a[2]/a[0]:6.1f} drift={100*a[3]/a[0]:5.1f}%")

    # ---- 4. instant ------------------------------------------------------
    print("\n== instant activations ==")
    starts = [i for i in range(1, n) if rows[i]["instantStart"]]
    for i in starts:
        r = rows[i]
        j = i
        while j < n and rows[j]["instantActive"]:
            j += 1
        dur = (j - i) * dt
        print(f"  t={r['t']:6d} s={r['s']:8.1f} dur={dur:.2f}s gauge0={r['instantGauge']:.0f} "
              f"speed={r['speed']:.1f} state={names.get(r['physicsState'],str(r['physicsState']))}")

    # ---- 5. nitro use ----------------------------------------------------
    print("\n== nitro uses ==")
    uses = [i for i in range(1, n) if rows[i]["nitroUse"]]
    for i in uses:
        r = rows[i]
        j = i
        boost = 0
        while j < n and rows[j]["physicsState"] in (3, 4, 10):
            boost += 1
            j += 1
        # how long was the slot held before use
        print(f"  t={r['t']:6d} s={r['s']:8.1f} speed={r['speed']:.1f} "
              f"boost_dur={boost*dt:.2f}s drift={r['drift']} gauge={r['gauge']:.2f} "
              f"nitro_left={r['nitro']}")

    # ---- 6. speed histogram ---------------------------------------------
    print("\n== display speed histogram ==")
    edges = [0, 100, 150, 200, 220, 240, 250, 260, 270, 280, 290, 300, 320]
    hist = defaultdict(int)
    for r in rows:
        for lo, hi in zip(edges, edges[1:]):
            if lo <= r["speed"] < hi:
                hist[(lo, hi)] += 1
                break
    for lo, hi in zip(edges, edges[1:]):
        c = hist[(lo, hi)]
        print(f"  {lo:3d}-{hi:3d} km/h: {c*dt:6.2f}s ({100*c/n:5.1f}%)")


if __name__ == "__main__":
    main()
