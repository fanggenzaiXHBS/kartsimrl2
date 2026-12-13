"""Wire protocol shared by the Python trainer and the Node physics worker."""
from __future__ import annotations

import os
import struct

# KART_OBS_EXTRA=1 appends 4 native run-state columns (see env/observation.mjs).
# KART_OBS_TERRAIN=1 appends 18 terrain-probe columns (3 distances x 3 offsets,
# height + surface token).
BASE_OBS_DIM = (88
                + (4 if os.environ.get("KART_OBS_EXTRA") == "1" else 0)
                + (18 if os.environ.get("KART_OBS_TERRAIN") == "1" else 0))
# KART_OBS_STACK="0,8,32" stacks the observation at the given decision lags.
_STACK_SPEC = os.environ.get("KART_OBS_STACK", "").strip()
OBS_STACK_LAGS = tuple(int(part) for part in _STACK_SPEC.split(",")) if _STACK_SPEC else ()
OBS_DIM = BASE_OBS_DIM * (len(OBS_STACK_LAGS) if OBS_STACK_LAGS else 1)
ACTION_DIMS = (4, 3, 2, 2, 2)
N_ACTION_HEADS = len(ACTION_DIMS)
MASK_FLAT_DIM = sum(ACTION_DIMS)

# Frame header: episode, reward, steps, distance, speed, lap, flags, failCode,
# wallTicks, gaugeEvents, spawnKind, reserved, finishMs, boostUses,
# instantUses, gaugeWastedSlots, boostState, boostRemainingMs.
HEADER_STRUCT = struct.Struct("<IfIffHBBIHBBIHHfBH")
HEADER_BYTES = HEADER_STRUCT.size  # 47
MASK_BYTES = N_ACTION_HEADS
FRAME_BYTES = HEADER_BYTES + OBS_DIM * 4 + MASK_BYTES

FLAG_TERMINATED = 1
FLAG_TRUNCATED = 2
FLAG_FINISHED = 4
FLAG_FAILED = 8
FLAG_RESET = 16

FAIL_NAMES = {0: "", 1: "off-track", 2: "airborne", 3: "stalled", 4: "timeout"}

SPAWN_STRUCT = struct.Struct("<fffBffBB")

# Commands
CMD_RESET_ALL = 0
CMD_STEP = 1
CMD_RESET_ONE = 2
CMD_CLOSE = 3
CMD_HELLO = 4
CMD_STEP_ONE = 5
CMD_STATS = 6
CMD_SAVE = 7
CMD_RESTORE = 8


def encode_packet(command: int, payload: bytes = b"") -> bytes:
    body = struct.pack("<B", command) + payload
    return struct.pack("<I", len(body)) + body


def action_array_to_bytes(actions) -> bytes:
    """actions: (n, 5) integer array-like."""
    out = bytearray(len(actions) * 5)
    for i, row in enumerate(actions):
        base = i * 5
        out[base + 0] = int(row[0]) & 0xFF
        out[base + 1] = int(row[1]) & 0xFF
        out[base + 2] = int(row[2]) & 0xFF
        out[base + 3] = int(row[3]) & 0xFF
        out[base + 4] = int(row[4]) & 0xFF
    return bytes(out)


def reset_all_payload(mode: int, seed: int) -> bytes:
    return struct.pack("<BI", mode, seed & 0xFFFFFFFF)


def reset_one_payload(index: int, mode: int, seed: int, spawn: dict | None) -> bytes:
    head = struct.pack("<BBIB", index, mode, seed & 0xFFFFFFFF, 1 if spawn else 0)
    if not spawn:
        return head
    return head + SPAWN_STRUCT.pack(
        float(spawn.get("s", 0.0)), float(spawn.get("lane", 0.0)),
        float(spawn.get("speed", 0.0)), int(spawn.get("nitro", 0)),
        float(spawn.get("instant", 0.0)), float(spawn.get("gauge", 0.0)),
        int(spawn.get("lap", 0)), 1 if spawn.get("startWindow") else 0)


def start_spawn() -> dict:
    return {"kind": "start", "s": 0.0, "lane": 0.0, "speed": 0.0, "nitro": 0,
            "instant": 0.0, "gauge": 0.0, "lap": 0, "startWindow": True}
