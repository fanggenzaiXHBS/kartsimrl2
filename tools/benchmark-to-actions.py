#!/usr/bin/env python3
"""Convert a KartSim key-edge recording into a 5-head action sequence.

Record format: {"configuration": {...}, "actionIds": {...}, "edges": [[ms, id, down], ...]}
  ids: 0 left, 1 right, 2 forward, 3 brake/reverse, 4 drift, 5 nitro, 8 instant

Action heads (env/action.mjs):
  direction 4: none / left / right / both
  throttle  3: accelerate / release / brake
  drift     2: off / on
  nitro     2: off / on   (press edge)
  instant   2: off / on   (press edge)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

LEFT, RIGHT, FORWARD, BRAKE, DRIFT, NITRO, INSTANT = 0, 1, 2, 3, 4, 5, 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("record")
    parser.add_argument("out")
    parser.add_argument("--decision-ms", type=int, default=16)
    parser.add_argument("--track", default=None)
    parser.add_argument("--start-slot", type=int, default=None)
    args = parser.parse_args()

    record = json.loads(Path(args.record).read_text())
    config = record.get("configuration", {})
    edges = sorted(record["edges"], key=lambda e: (e[0], e[2]))  # releases before presses
    decision_ms = args.decision_ms or int(config.get("controlMs", 16))
    start_slot = args.start_slot
    if start_slot is None:
        start_slot = int(config.get("startSlot", 0))

    # Last event time, rounded up to a decision boundary.
    last_ms = max((e[0] for e in edges), default=0)
    steps = (last_ms + decision_ms - 1) // decision_ms + 1

    # Group edges by frame. A key with a down AND an up at the same timestamp
    # is a within-frame tap: the browser dispatches keydown then keyup before
    # the next physics frame, so the frame must still carry a press edge.
    by_time = defaultdict(list)
    for t, action_id, down in edges:
        by_time[t].append((action_id, down))

    held = set()
    actions = []
    for step in range(steps):
        now = step * decision_ms
        events = by_time.get(now, [])
        down_ids = {a for a, d in events if d}
        # File order matters: a release+repress in the same frame (forward at
        # 1632) leaves the key held, while a tap (nitro at 3008) leaves it up.
        for action_id, down in events:
            if down:
                held.add(action_id)
            else:
                held.discard(action_id)
        # The frame must still carry a press for any key pressed in it, even
        # if the recording releases it at the same timestamp.
        active = held | down_ids
        l, r = LEFT in active, RIGHT in active
        direction = 3 if (l and r) else (1 if l else (2 if r else 0))
        throttle = 2 if BRAKE in active else (0 if FORWARD in active else 1)
        actions.append([
            direction, throttle,
            1 if DRIFT in active else 0,
            1 if (NITRO in active or NITRO in down_ids) else 0,
            1 if (INSTANT in active or INSTANT in down_ids) else 0,
        ])
        # Impulse keys never stay held; their next frame returns to 0.
        held -= {NITRO, INSTANT}

    out = {
        "version": 1,
        "stage": 0,
        "track": args.track or config.get("track", "village_R01"),
        "decisionMs": decision_ms,
        "spawn": {
            "kind": "start", "s": 0.0, "lane": 0.0, "speed": 0.0,
            "nitro": 0, "instant": 0.0, "gauge": 0.0, "lap": 0,
            "startWindow": True, "startSlot": start_slot,
        },
        "actions": actions,
        "finishTimeMs": None,
        "finished": None,
        "source": Path(args.record).name,
    }
    Path(args.out).write_text(json.dumps(out))
    idx = defaultdict(list)
    for i, a in enumerate(actions):
        for head, val in enumerate(a):
            if val:
                idx[head].append(i * decision_ms)
    print(f"wrote {args.out}: {steps} steps, {decision_ms} ms")
    names = ["direction", "throttle", "drift", "nitro", "instant"]
    for head, times in sorted(idx.items()):
        print(f"  {names[head]}: {len(times)} nonzero, first {times[0]}")


if __name__ == "__main__":
    main()
