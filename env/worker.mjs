/**
 * Batched physics worker. One process owns E independent KartSim environments
 * and talks to the Python trainer over a Unix domain socket (POSIX) or a
 * loopback TCP socket (Windows; transport selected by argv[6]).
 *
 * Wire format (little endian, both directions):
 *   <u32 length><u8 cmd><payload>
 *
 * Commands
 *   0 reset all   <mode u8><seed u32>
 *   1 step all    <E × 5 action bytes>
 *   2 reset one   <index u8><mode u8><seed u32><hasSpawn u8>[spawn…]
 *   3 close
 *   4 hello       (respond with a JSON hello frame)
 *   5 step one    <index u8><5 action bytes>
 *   6 stats       (respond with a JSON memory frame)
 *
 * Spawn payload (hasSpawn=1):
 *   <s f32><lane f32><speed f32><nitro u8><instant f32><gauge f32>
 *   <lap u8><startWindow u8>
 *
 * Response: one packet with M frames:
 *   <u32 length><u16 count><frame × count>
 * Frame: header 47 bytes + obs 88 × f32 + 5 mask bytes
 *   <episode u32><reward f32><steps u32><distance f32><speed f32>
 *   <lap u16><flags u8><failCode u8><wallTicks u32><gaugeEvents u16>
 *   <spawnKind u8><reserved u8><finishMs u32><boostUses u16><instantUses u16>
 *   <gaugeWastedSlots f32><boostState u8><boostRemainingMs u16>
 *   boostState is the native physics state when it is a booster (3 nitro,
 *   4 team, 10 dual) and 0 otherwise; it is not part of the 88-wide
 *   observation, so the trainer can only see it here.
 *   mask: one byte per action head; bit k = action k is valid for the
 *   observation in this frame.
 */
import fs from "node:fs";
import net from "node:net";
import { loadKartSimWorld } from "./world.mjs";
import { buildTrackProvider } from "./provider.mjs";
import { KartSimEnv } from "./env.mjs";
import { OBS_DIM } from "./observation.mjs";
import { ACTION_DIMS } from "./action.mjs";
import { snapshotEnv, restoreEnv } from "../tools/state-snapshot.mjs";

const socketPath = process.argv[2];
const ENV_COUNT = Math.max(1, Number(process.argv[3] ?? 1));
const SEED = Number(process.argv[4] ?? 1) >>> 0;
const GAUGE_BONUS = process.argv[5] !== "0";
// "unix" (socket path) or "tcp" (port on 127.0.0.1); pool.py picks tcp on Windows.
const TRANSPORT = process.argv[6] ?? "unix";
const HEADER = 47;
const MASK_BYTES = ACTION_DIMS.length;
const FRAME = HEADER + OBS_DIM * 4 + MASK_BYTES;
const FLAG_TERMINATED = 1;
const FLAG_TRUNCATED = 2;
const FLAG_FINISHED = 4;
const FLAG_FAILED = 8;
const FLAG_RESET = 16;
const FAIL_CODES = { "": 0, "off-track": 1, airborne: 2, stalled: 3, timeout: 4 };

if (!socketPath) throw new Error("worker: listen address required");
if (TRANSPORT !== "unix" && TRANSPORT !== "tcp") {
  throw new Error(`worker: unknown transport ${TRANSPORT}`);
}

function log(...args) {
  console.error("[worker]", ...args);
}

const startedAt = performance.now();
const world = await loadKartSimWorld({
  trackFile: process.env.KART_TRACK_FILE || undefined,
  trackId: process.env.KART_TRACK_ID || undefined,
  lapTarget: process.env.KART_LAP_TARGET
    ? Math.max(1, Number(process.env.KART_LAP_TARGET)) : undefined,
});
const provider = buildTrackProvider(world.track, world.lapPath);
const envs = Array.from({ length: ENV_COUNT }, () => new KartSimEnv({
  world, provider, seed: SEED, gaugeBonus: GAUGE_BONUS,
}));
log(`ready envs=${ENV_COUNT} loadMs=${Math.round(performance.now() - startedAt)}`);

// One JSON line per finished episode (training and evaluation), appended to
// KART_EPISODE_LOG when the trainer sets it. The trainer reads the file to
// report why episodes end, where they end, and how the time was spent.
const EPISODE_LOG = process.env.KART_EPISODE_LOG || "";
const EPISODE_KIND = process.env.KART_EPISODE_KIND || "train";

function logEpisode(env, index) {
  if (!EPISODE_LOG) return;
  try {
    fs.appendFileSync(EPISODE_LOG, `${JSON.stringify({
      kind: EPISODE_KIND, t: Date.now(), pid: process.pid, env: index,
      episode: env.episode, seed: env.seed, ...env.episodeSummary(),
    })}\n`);
  } catch (error) {
    log("episode log failed:", String(error));
  }
}

function frameBuffer(env, result, resetFlag) {
  const buffer = Buffer.allocUnsafe(FRAME);
  buffer.fill(0, 0, HEADER);
  const view = new DataView(buffer.buffer, buffer.byteOffset, FRAME);
  const info = result ? result.info : env.info();
  const obs = result ? result.obs : env.obs;
  let flags = 0;
  if (result?.terminated) flags |= FLAG_TERMINATED;
  if (result?.truncated) flags |= FLAG_TRUNCATED;
  if (info.finished) flags |= FLAG_FINISHED;
  if (info.failed) flags |= FLAG_FAILED;
  if (resetFlag) flags |= FLAG_RESET;
  view.setUint32(0, env.episode >>> 0, true);
  view.setFloat32(4, result ? Math.fround(result.reward) : 0, true);
  view.setUint32(8, info.steps >>> 0, true);
  view.setFloat32(12, info.raceDistance, true);
  view.setFloat32(16, info.speed, true);
  view.setUint16(20, info.lap & 0xffff, true);
  view.setUint8(22, flags);
  view.setUint8(23, FAIL_CODES[info.failReason] ?? 0);
  view.setUint32(24, info.wallTicks >>> 0, true);
  view.setUint16(28, Math.min(0xffff, info.gaugeFullEvents), true);
  view.setUint8(30, env.spawn?.kind === "start" ? 0 : 1);
  view.setUint8(31, 0);
  view.setUint32(32, info.finishTimeMs >>> 0, true);
  view.setUint16(36, Math.min(0xffff, info.boostUses ?? 0), true);
  view.setUint16(38, Math.min(0xffff, info.instantUses ?? 0), true);
  view.setFloat32(40, Math.fround(info.gaugeWasted ?? 0), true);
  const runtime = env.vehicle?.runtime;
  const boostState = runtime && (runtime.physicsState === 3 || runtime.physicsState === 4 ||
    runtime.physicsState === 10) ? runtime.physicsState : 0;
  view.setUint8(44, boostState);
  view.setUint16(45, boostState ? Math.min(0xffff, Math.max(0, runtime.stateRemainingMs ?? 0)) : 0, true);
  Buffer.from(obs.buffer, obs.byteOffset, OBS_DIM * 4).copy(buffer, HEADER);
  const mask = env.actionMask();
  for (let h = 0; h < MASK_BYTES; h += 1) {
    buffer[HEADER + OBS_DIM * 4 + h] = mask[h] & 0xff;
  }
  return buffer;
}

function frameFor(env, result, reset) {
  if (result) return { buffer: frameBuffer(env, result, reset), env };
  return { buffer: frameBuffer(env, null, reset), env };
}

let socket;
let pending = Buffer.alloc(0);

function send(payload) {
  const header = Buffer.allocUnsafe(4);
  header.writeUInt32LE(payload.length, 0);
  socket.write(header);
  socket.write(payload);
}

function respond(frames) {
  const payload = Buffer.allocUnsafe(2 + frames.length * FRAME);
  payload.writeUInt16LE(frames.length, 0);
  frames.forEach((frame, index) => frame.buffer.copy(payload, 2 + index * FRAME));
  send(payload);
}

function parseSpawn(payload, offset) {
  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  const startWindow = payload[offset + 22] === 1;
  // For a start-line spawn the `lane` field carries the grid slot (0, 1, ...);
  // for a mid-track spawn it is the lateral offset in metres.
  const lane = view.getFloat32(offset + 4, true);
  const spawn = {
    kind: startWindow ? "start" : "mid",
    s: view.getFloat32(offset, true),
    lane,
    speed: view.getFloat32(offset + 8, true),
    nitro: payload[offset + 12],
    instant: view.getFloat32(offset + 13, true),
    gauge: view.getFloat32(offset + 17, true),
    lap: payload[offset + 21],
    startWindow,
  };
  if (startWindow && Number.isInteger(lane) && lane >= 0) spawn.startSlot = lane;
  return { spawn };
}

function resetAll(mode, seed) {
  const frames = envs.map((env, index) => {
    const result = env.reset({ mode, seed: (seed + index * 7919) >>> 0 });
    return frameFor(env, result, true);
  });
  respond(frames);
}

function resetOne(payload) {
  const index = payload[1];
  if (index >= ENV_COUNT) throw new Error(`env index ${index} out of range`);
  const mode = payload[2];
  const seed = new DataView(payload.buffer, payload.byteOffset, payload.byteLength)
    .getUint32(3, true);
  const hasSpawn = payload[7];
  let spawn;
  if (hasSpawn) spawn = parseSpawn(payload, 8).spawn;
  const env = envs[index];
  const result = env.reset({ mode, seed, spawn });
  respond([frameFor(env, result, true)]);
}

function stepAll(payload) {
  if (payload.length < 1 + ENV_COUNT * 5) throw new Error("step payload too short");
  const frames = envs.map((env, index) => {
    const action = Array.from(payload.subarray(1 + index * 5, 6 + index * 5));
    const result = env.step(action);
    if (result.terminated) {
      logEpisode(env, index);
      // Auto-reset: the next decision sees a fresh episode, standard for PPO.
      // Mode 2 = 25% start / 75% mid-track.
      env.reset({ mode: 2 });
      return frameFor(env, { ...result, obs: env.obs, info: result.info }, true);
    }
    return frameFor(env, result, false);
  });
  respond(frames);
}

function stepOne(payload) {
  const index = payload[1];
  if (index >= ENV_COUNT) throw new Error(`env index ${index} out of range`);
  const action = Array.from(payload.subarray(2, 7));
  const env = envs[index];
  const result = env.step(action);
  if (result.terminated) {
    logEpisode(env, index);
    env.reset({ mode: 2 });
    respond([frameFor(env, { ...result, obs: env.obs, info: result.info }, true)]);
    return;
  }
  respond([frameFor(env, result, false)]);
}

// Named snapshot slots stay in this process: a snapshot is an object graph
// (Maps, Sets, typed arrays), not something that can cross the socket.
const snapshots = new Map();

function saveAll(payload) {
  const slot = payload[1] ?? 0;
  snapshots.set(slot, envs.map((env) => snapshotEnv(env)));
  respond(envs.map((env) => frameFor(env, null, false)));
}

function restoreAll(payload) {
  const slot = payload[1] ?? 0;
  const saved = snapshots.get(slot);
  if (!saved) throw new Error(`no snapshot in slot ${slot}`);
  envs.forEach((env, index) => restoreEnv(env, saved[index]));
  respond(envs.map((env) => frameFor(env, null, false)));
}

function stats() {
  const memory = process.memoryUsage();
  const payload = Buffer.from(JSON.stringify({
    type: "stats", pid: process.pid, envs: ENV_COUNT, rss: memory.rss,
    heapUsed: memory.heapUsed, external: memory.external,
  }) + "\n");
  send(payload);
}

function hello() {
  const payload = Buffer.from(JSON.stringify({
    type: "hello", pid: process.pid, envs: ENV_COUNT, obsDim: OBS_DIM,
    actionDims: ACTION_DIMS, lapTarget: world.lapTarget,
    lapLength: world.lapPath.lapLength, track: world.trackId,
    gaugeBonus: GAUGE_BONUS, seed: SEED,
  }) + "\n");
  send(payload);
}

function handle(payload) {
  const command = payload[0];
  switch (command) {
    case 0: {
      const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
      resetAll(payload[1], view.getUint32(2, true));
      return;
    }
    case 1: stepAll(payload); return;
    case 2: resetOne(payload); return;
    case 5: stepOne(payload); return;
    case 6: stats(); return;
    case 3: socket.end(); process.exit(0); return;
    case 4: hello(); return;
    case 7: saveAll(payload); return;
    case 8: restoreAll(payload); return;
    default: throw new Error(`unknown worker command ${command}`);
  }
}

const connected = () => { hello(); };
socket = TRANSPORT === "tcp"
  ? net.connect(Number(socketPath), "127.0.0.1", connected)
  : net.connect(socketPath, connected);
socket.setNoDelay(true);
socket.on("data", (chunk) => {
  pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
  while (pending.length >= 4) {
    const length = pending.readUInt32LE(0);
    if (pending.length < 4 + length) break;
    const payload = pending.subarray(4, 4 + length);
    pending = pending.subarray(4 + length);
    try {
      handle(payload);
    } catch (error) {
      log("error:", error && error.stack ? error.stack : String(error));
      process.exit(1);
    }
  }
});
socket.on("error", (error) => {
  log("socket error:", error.message);
  process.exit(1);
});
socket.on("close", () => process.exit(0));
