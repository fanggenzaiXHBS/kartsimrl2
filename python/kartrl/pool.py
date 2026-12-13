"""Multi-process KartSim physics pool over Unix sockets or loopback TCP."""
from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .protocol import (
    ACTION_DIMS, FRAME_BYTES, HEADER_BYTES, HEADER_STRUCT, MASK_BYTES, MASK_FLAT_DIM,
    OBS_DIM, CMD_CLOSE, CMD_RESET_ALL,
    CMD_RESET_ONE, CMD_RESTORE, CMD_SAVE, CMD_STATS, CMD_STEP, CMD_STEP_ONE,
    action_array_to_bytes, encode_packet,
    reset_all_payload, reset_one_payload,
)

RL_ROOT = Path(__file__).resolve().parents[2]


class PoolError(RuntimeError):
    pass


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise PoolError("worker closed the socket")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class Worker:
    def __init__(self, index: int, socket_path: Path, log_path: Path, gauge_bonus: bool,
                 envs: int = 1, seed: int = 1, transport: str = "unix",
                 episode_log: str | None = None, episode_kind: str = "train"):
        self.index = index
        self.socket_path = socket_path
        self.log_path = log_path
        self.gauge_bonus = gauge_bonus
        self.transport = transport
        self.episode_log = episode_log
        self.episode_kind = episode_kind
        if transport == "tcp":
            # Windows has no AF_UNIX; bind an ephemeral loopback port instead.
            self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server.bind(("127.0.0.1", 0))
            self.address = str(self.server.getsockname()[1])
        else:
            self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.server.bind(str(socket_path))
            self.address = str(socket_path)
        self.server.listen(1)
        self.server.settimeout(300)
        args = [os.environ.get("KART_NODE", "node"),
                "--import", "./env/register-raw.mjs", "--import", "tsx",
                "env/worker.mjs", self.address, str(envs), str(seed),
                "1" if gauge_bonus else "0", transport]
        self.proc = None
        self.log_file = open(log_path, "ab", buffering=0)
        self.log_file.write(f"\n--- worker {index} start {time.time():.0f} ---\n".encode())
        self.sock = None
        self.hello = None
        self.envs = 0
        self._launch(args)

    def _launch(self, args):
        env = dict(os.environ)
        if self.episode_log:
            env["KART_EPISODE_LOG"] = str(self.episode_log)
            env["KART_EPISODE_KIND"] = self.episode_kind
        else:
            env.pop("KART_EPISODE_LOG", None)
        self.proc = subprocess.Popen(
            args, cwd=str(RL_ROOT), stdout=self.log_file, stderr=self.log_file,
            stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        client, _ = self.server.accept()
        client.settimeout(300)
        self.sock = client
        self.hello = self._read_packet_json()

    def _read_packet_json(self):
        length = struct.unpack("<I", _recv_exact(self.sock, 4))[0]
        payload = _recv_exact(self.sock, length)
        return json.loads(payload.decode("utf-8").strip())

    def configure(self, envs: int, seed: int):
        # The env count is a launch argument; the pool only spawns workers with
        # the right size from the start.
        if envs != self.hello.get("envs"):
            raise PoolError(f"worker envs mismatch: {self.hello.get('envs')} != {envs}")
        self.envs = envs
        self.seed = seed

    def send(self, packet: bytes):
        self.sock.sendall(packet)

    def recv_frames(self) -> list[bytes]:
        length = struct.unpack("<I", _recv_exact(self.sock, 4))[0]
        payload = _recv_exact(self.sock, length)
        count = struct.unpack_from("<H", payload, 0)[0]
        expected = 2 + count * FRAME_BYTES
        if length != expected:
            raise PoolError(f"frame packet length mismatch: {length} != {expected}")
        return [payload[2 + i * FRAME_BYTES: 2 + (i + 1) * FRAME_BYTES] for i in range(count)]

    def close(self):
        try:
            self.sock.sendall(encode_packet(CMD_CLOSE))
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        try:
            self.server.close()
        except Exception:
            pass
        if self.transport != "tcp":
            try:
                os.unlink(self.socket_path)
            except FileNotFoundError:
                pass
        try:
            self.log_file.close()
        except Exception:
            pass


class VecBatch:
    """One decoded response set from the whole pool."""

    def __init__(self, frames: list[bytes], env_count: int):
        self.obs = np.empty((env_count, OBS_DIM), dtype=np.float32)
        self.reward = np.zeros(env_count, dtype=np.float32)
        self.episode = np.zeros(env_count, dtype=np.uint32)
        self.steps = np.zeros(env_count, dtype=np.uint32)
        self.distance = np.zeros(env_count, dtype=np.float32)
        self.speed = np.zeros(env_count, dtype=np.float32)
        self.lap = np.zeros(env_count, dtype=np.uint16)
        self.flags = np.zeros(env_count, dtype=np.uint8)
        self.fail = np.zeros(env_count, dtype=np.uint8)
        self.wall_ticks = np.zeros(env_count, dtype=np.uint32)
        self.gauge_events = np.zeros(env_count, dtype=np.uint16)
        self.spawn_kind = np.zeros(env_count, dtype=np.uint8)
        self.finish_ms = np.zeros(env_count, dtype=np.uint32)
        self.boost_uses = np.zeros(env_count, dtype=np.uint16)
        self.instant_uses = np.zeros(env_count, dtype=np.uint16)
        self.gauge_wasted = np.zeros(env_count, dtype=np.float32)
        # Native booster state (3 nitro / 4 team / 10 dual, else 0) and its
        # remaining time: not visible in the observation, diagnostics and
        # exploration read them from here.
        self.boost_state = np.zeros(env_count, dtype=np.uint8)
        self.boost_remain_ms = np.zeros(env_count, dtype=np.float32)
        # (env, 13) flattened per-head action validity for the observation in
        # this frame: one mask shared by sampling, update, eval, exploration.
        self.mask = np.zeros((env_count, MASK_FLAT_DIM), dtype=bool)
        for i, frame in enumerate(frames):
            self.obs[i] = np.frombuffer(frame, dtype="<f4", count=OBS_DIM, offset=HEADER_BYTES)
            self.episode[i], self.reward[i], self.steps[i], self.distance[i], self.speed[i], \
                self.lap[i], self.flags[i], self.fail[i], self.wall_ticks[i], \
                self.gauge_events[i], self.spawn_kind[i], _, self.finish_ms[i], \
                self.boost_uses[i], self.instant_uses[i], self.gauge_wasted[i], \
                self.boost_state[i], boost_remain = HEADER_STRUCT.unpack_from(frame, 0)
            self.boost_remain_ms[i] = boost_remain
            mask_offset = HEADER_BYTES + OBS_DIM * 4
            cursor = 0
            for head, size in enumerate(ACTION_DIMS):
                bits = frame[mask_offset + head]
                for k in range(size):
                    self.mask[i, cursor + k] = bool(bits & (1 << k))
                cursor += size
        self.done = (self.flags & 1).astype(bool)
        self.finished = (self.flags & 4).astype(bool)
        self.failed = (self.flags & 8).astype(bool)
        self.reset = (self.flags & 16).astype(bool)


def merge_batches(batches: list[VecBatch]) -> VecBatch:
    """Stack per-env batches (from reset_one) into one pool-sized batch."""
    out = VecBatch([], 0)
    for name in ("obs", "reward", "episode", "steps", "distance", "speed", "lap", "flags",
                 "fail", "wall_ticks", "gauge_events", "spawn_kind", "finish_ms",
                 "boost_uses", "instant_uses", "gauge_wasted", "boost_state",
                 "boost_remain_ms", "mask"):
        setattr(out, name, np.concatenate([getattr(b, name) for b in batches], axis=0))
    out.done = (out.flags & 1).astype(bool)
    out.finished = (out.flags & 4).astype(bool)
    out.failed = (out.flags & 8).astype(bool)
    out.reset = (out.flags & 16).astype(bool)
    return out


class WorkerPool:
    def __init__(self, workers: int = 2, envs_per_worker: int = 4, seed: int = 1,
                 gauge_bonus: bool = True, log_dir: str | Path | None = None,
                 log_name: str = "workers", episode_log: str | Path | None = None,
                 episode_kind: str = "train"):
        self.workers = max(1, int(workers))
        self.envs_per_worker = max(1, int(envs_per_worker))
        self.n_envs = self.workers * self.envs_per_worker
        self.seed = int(seed)
        transport = os.environ.get("KART_WORKER_TRANSPORT", "").lower()
        if not transport:
            transport = "tcp" if sys.platform == "win32" else "unix"
        if transport not in ("unix", "tcp"):
            raise PoolError(f"unknown KART_WORKER_TRANSPORT {transport!r}")
        self.transport = transport
        self.socket_dir = Path(tempfile.mkdtemp(prefix="kartrl-"))
        self.log_dir = Path(log_dir) if log_dir else RL_ROOT / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._workers: list[Worker] = []
        started = time.time()
        for i in range(self.workers):
            path = self.socket_dir / f"worker-{i}.sock"
            worker = Worker(i, path, self.log_dir / f"{log_name}-{i}.log", gauge_bonus,
                            envs=self.envs_per_worker, seed=seed + i * 104729,
                            transport=transport, episode_log=episode_log,
                            episode_kind=episode_kind)
            worker.configure(self.envs_per_worker, seed + i * 104729)
            self._workers.append(worker)
        self.startup_seconds = time.time() - started
        self.hello = self._workers[0].hello

    def reset_all(self, mode: int = 0, seed: int | None = None) -> VecBatch:
        s = self.seed if seed is None else int(seed)
        for i, worker in enumerate(self._workers):
            worker.send(encode_packet(CMD_RESET_ALL, reset_all_payload(mode, s + i * 104729)))
        frames = []
        for worker in self._workers:
            frames.extend(worker.recv_frames())
        return VecBatch(frames, self.n_envs)

    def step(self, actions: np.ndarray) -> VecBatch:
        actions = np.asarray(actions)
        if actions.shape != (self.n_envs, 5):
            raise PoolError(f"actions shape {actions.shape} != ({self.n_envs}, 5)")
        for i, worker in enumerate(self._workers):
            start = i * self.envs_per_worker
            subset = actions[start:start + self.envs_per_worker]
            worker.send(encode_packet(CMD_STEP, action_array_to_bytes(subset)))
        frames = []
        for worker in self._workers:
            frames.extend(worker.recv_frames())
        return VecBatch(frames, self.n_envs)

    def reset_one(self, index: int, mode: int, seed: int, spawn: dict | None) -> VecBatch:
        worker_index = index // self.envs_per_worker
        local_index = index % self.envs_per_worker
        worker = self._workers[worker_index]
        worker.send(encode_packet(CMD_RESET_ONE,
                                  reset_one_payload(local_index, mode, seed, spawn)))
        frames = worker.recv_frames()
        return VecBatch(frames, 1)

    def step_one(self, index: int, action) -> VecBatch:
        worker_index = index // self.envs_per_worker
        local_index = index % self.envs_per_worker
        worker = self._workers[worker_index]
        payload = bytes([local_index]) + bytes(int(v) & 0xFF for v in action)
        worker.send(encode_packet(CMD_STEP_ONE, payload))
        return VecBatch(worker.recv_frames(), 1)

    def save_all(self, slot: int = 0) -> VecBatch:
        """Snapshot every environment inside its worker, under a slot number."""
        for worker in self._workers:
            worker.send(encode_packet(CMD_SAVE, bytes([slot & 0xFF])))
        frames = []
        for worker in self._workers:
            frames.extend(worker.recv_frames())
        return VecBatch(frames, self.n_envs)

    def restore_all(self, slot: int = 0) -> VecBatch:
        """Put every environment back to the snapshot saved under the slot."""
        for worker in self._workers:
            worker.send(encode_packet(CMD_RESTORE, bytes([slot & 0xFF])))
        frames = []
        for worker in self._workers:
            frames.extend(worker.recv_frames())
        return VecBatch(frames, self.n_envs)

    def worker_stats(self) -> dict:
        for worker in self._workers:
            worker.send(encode_packet(CMD_STATS))
        rss = 0
        heap = 0
        for worker in self._workers:
            info = worker._read_packet_json()
            rss += int(info.get("rss", 0))
            heap += int(info.get("heapUsed", 0))
        return {"workerRss": rss, "workerHeap": heap,
                "workerRssMB": round(rss / 1048576, 1)}

    def close(self):
        for worker in self._workers:
            worker.close()
        try:
            shutil.rmtree(self.socket_dir, ignore_errors=True)
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
