/**
 * Replay an action log through the native physics and export a standard .ksv.
 *
 * usage: node --import ./env/register-raw.mjs --import tsx tools/export-ksv.mjs <actions.json> <out.ksv>
 *
 * The action log is produced by the trainer's deterministic evaluation:
 *   { spawn, actions, finishTimeMs, track }
 * The ghost is sampled on the release's 100 ms grid with the native pose
 * interpolation rules and written through the native KSV encoder.
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv, DECISION_MS } from "../env/env.mjs";
import { NATIVE_SRC } from "../env/native.mjs";

const inputPath = process.argv[2];
const outputPath = process.argv[3];
if (!inputPath || !outputPath) {
  console.error("usage: export-ksv.mjs <actions.json> <out.ksv>");
  process.exit(2);
}
const log = JSON.parse(fs.readFileSync(inputPath, "utf8"));
const actions = log.actions ?? [];
if (!actions.length) {
  console.error("export-ksv: action log is empty");
  process.exit(2);
}
const logDecisionMs = Number(log.decisionMs ?? DECISION_MS);
if (logDecisionMs !== DECISION_MS) {
  console.error(`export-ksv: action log is ${logDecisionMs} ms but env is ${DECISION_MS} ms`);
  process.exit(2);
}

const { PL } = await import(path.join(NATIVE_SRC, "generated/world.js"));
const { encodeKsvFile, decodeKsvFile } = await import(
  path.join(NATIVE_SRC, "game/ghost/ksv-codec.ts"));
const { ksvCompression } = await import(path.join(NATIVE_SRC, "codecs/ksv-compression.ts"));

const Z_CEILING = 1500; // village_R01; transformer_r02 uses 3000.
// The native replay clock starts at the countdown and GO is 7000 ms in; the
// game's Ghost recorder therefore stores the 7 s lead-in at the front.
export const LEAD_IN_MS = 7000;
// Native KSV wire scale: G6 = 10 (0.1 m integers), not 6. The game's
// replay decodes x/y with /10; using 6 squashed every pose to 60% of the
// track and made the ghost drift off the road.
const G6 = 10, WD = 590, VD = 50, QN = 10000, LC = 3000;
const f32 = Math.fround;
const clamp = (v, lo, hi) => (v > hi ? hi : v < lo ? lo : v);

function poseOf(env, timeMs, status) {
  const body = env.vehicle.body;
  const q = PL(body);
  return {
    timeMs,
    x: body.position.x,
    y: -body.position.z,
    z: body.position.y,
    w: q.w, qx: q.x, qy: q.y, qz: q.z,
    status,
  };
}

/** Upright quaternion that yaws along the recorded path (native body basis). */
function yawQuaternion(poses, index) {
  const a = poses[Math.max(0, index - 1)];
  const b = poses[Math.min(poses.length - 1, index + 1)];
  // poses are in KSV coords: x, y = -clientZ, z = clientY.
  let fx = b.x - a.x;
  let fz = -(b.y - a.y);
  if (Math.hypot(fx, fz) < 1e-3) { fx = 0; fz = -1; }
  const length = Math.hypot(fx, fz) || 1;
  const forward = { x: fx / length, y: 0, z: fz / length };
  const up = { x: 0, y: 1, z: 0 };
  const right = { x: forward.z, y: 0, z: -forward.x };
  const q = PL({ right, forward, up });
  return q;
}

function statusFlags(stateCode, drifting, instantActive) {
  const table = { 1: 7, 2: 3, 3: 1, 4: 2, 5: 1, 6: 1, 7: 1, 8: 1, 13: 5, 14: 6, 18: 4 };
  let flags = (table[stateCode] ?? 0) & 7;
  if (drifting) flags |= 128;
  if (stateCode === 10) flags |= 8192;
  if (instantActive) flags |= 32768;
  return flags & 0xffff;
}

function encodeStamp(pose) {
  const z = clamp(pose.z, -10, Z_CEILING);
  return {
    time: Math.trunc((pose.timeMs >>> 0) / 100),
    x: Math.trunc(clamp(pose.x, -LC, LC) * G6),
    y: Math.trunc(clamp(pose.y, -LC, LC) * G6),
    z: Math.trunc(f32(f32(z) - WD) * VD),
    w: Math.trunc(f32(pose.w) * QN),
    qx: Math.trunc(f32(pose.qx) * QN),
    qy: Math.trunc(f32(pose.qy) * QN),
    qz: Math.trunc(f32(pose.qz) * QN),
    status: pose.status & 0xffff,
  };
}

const dot4 = (a, b) => a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
const norm4 = (q) => {
  const n = Math.hypot(q.w, q.x, q.y, q.z) || 1;
  return { w: q.w / n, x: q.x / n, y: q.y / n, z: q.z / n };
};
function slerp(a, b, t) {
  let bb = { ...b };
  let cos = dot4(a, bb);
  if (cos < 0) { bb = { w: -bb.w, x: -bb.x, y: -bb.y, z: -bb.z }; cos = -cos; }
  if (cos > 0.9995) {
    return norm4({ w: a.w + (bb.w - a.w) * t, x: a.x + (bb.x - a.x) * t,
      y: a.y + (bb.y - a.y) * t, z: a.z + (bb.z - a.z) * t });
  }
  const theta = Math.acos(clamp(cos, -1, 1));
  const sinTheta = Math.sin(theta);
  const wa = Math.sin((1 - t) * theta) / sinTheta;
  const wb = Math.sin(t * theta) / sinTheta;
  return { w: a.w * wa + bb.w * wb, x: a.x * wa + bb.x * wb,
    y: a.y * wa + bb.y * wb, z: a.z * wa + bb.z * wb };
}
function interpolatePose(previous, current, fraction) {
  const quaternion = slerp(
    { w: previous.w, x: previous.qx, y: previous.qy, z: previous.qz },
    { w: current.w, x: current.qx, y: current.qy, z: current.qz }, fraction);
  const t = fraction;
  const lerp = (a, b) => f32(f32(f32(b - a) * t) + a);
  return {
    timeMs: current.timeMs,
    x: lerp(previous.x, current.x), y: lerp(previous.y, current.y),
    z: lerp(previous.z, current.z),
    w: quaternion.w, qx: quaternion.x, qy: quaternion.y, qz: quaternion.z,
    status: current.status,
  };
}

/** Native GhostPoseRecorder: 100 ms grid, interpolated from the last pose. */
class PoseRecorder {
  constructor() {
    this.stamps = [];
    this.started = false;
    this.stopped = false;
    this.baseTime = 0;
    this.nextGrid = 0;
    this.previousTime = 0;
    this.previous = undefined;
  }
  begin(pose) {
    this.stamps.push({ ...pose, timeMs: 0, status: 0 });
  }
  update(pose) {
    if (this.stopped) return false;
    if (!this.started) {
      this.started = true;
      this.baseTime = pose.timeMs;
      this.nextGrid = pose.timeMs;
      this.previousTime = pose.timeMs;
      this.previous = pose;
      this.stamps.push({ ...pose, timeMs: 0 });
      return true;
    }
    if (pose.timeMs - this.baseTime >= 600_000) { this.stopped = true; return false; }
    if (pose.timeMs - this.nextGrid < 100) {
      this.previousTime = pose.timeMs;
      this.previous = pose;
      return false;
    }
    const advance = Math.floor((pose.timeMs - this.nextGrid) / 100) * 100;
    this.nextGrid += advance;
    const previous = this.previous;
    const interval = pose.timeMs - this.previousTime;
    const fraction = interval <= 0 ? 1 : f32(f32(this.nextGrid - this.previousTime) / f32(interval));
    const interpolated = interpolatePose(previous, pose, fraction);
    this.stamps.push({ ...interpolated, timeMs: this.nextGrid - this.baseTime });
    this.previousTime = this.nextGrid;
    return true;
  }
}

export async function buildKsv(log) {
  const world = await loadKartSimWorld();
  const provider = buildTrackProvider(world.track, world.lapPath);
  const env = new KartSimEnv({ world, provider, seed: 1 });
  env.rewardGaugeBonus = false;
  // Grid slot: top-level startSlot (new exports), else the spawn's own, else 1.
  env.reset({ mode: 3, spawn: { ...log.spawn,
    startSlot: log.startSlot ?? log.spawn?.startSlot ?? 1 } });
  const recorder = new PoseRecorder();
  const capture = () => poseOf(env, env.nowMs, statusFlags(
    env.vehicle.runtime.physicsState, env.vehicle.state.drifting,
    env.vehicle.runtime.instantAccelerationActive));
  recorder.begin(capture());
  const sampledPoses = [];
  let finishMs = 0;
  for (let i = 0; i < log.actions.length; i += 1) {
    const step = env.step(log.actions[i]);
    const pose = capture();
    recorder.update(pose);
    sampledPoses.push(pose);
    if (env.nowMs % 100 === 0) { /* grid handled by recorder */ }
    if (step.terminated) {
      if (env.finished) finishMs = env.finishTimeMs;
      break;
    }
  }
  const elapsed = finishMs || env.nowMs;
  if (env.finished) {
    // The recorder only writes 100 ms grid points, so it can stop just short of
    // the line. Append a finish pose one grid tick later, nudged 1.5 m along
    // the route centreline (not the body forward axis: a kart can cross the
    // line diagonally, and a body-axis nudge only moves it sideways). The
    // 0.1 m-quantized ghost then unambiguously crosses the line in a route
    // replay; the header keeps the exact finish time.
    const finalPose = capture();
    const last = recorder.stamps[recorder.stamps.length - 1];
    const finalTime = Math.max(
      Math.ceil(finishMs / 100) * 100, (last?.timeMs ?? 0) + 100);
    const route = world.track.getRouteState(env.vehicle);
    const local = ((route.distance % provider.lapLength) + provider.lapLength) %
      provider.lapLength;
    const routeForward = provider.sample(local).forward;
    // pose.x/pose.y are client x / -client z; pose.z is altitude.
    const crossingPose = {
      ...finalPose,
      x: finalPose.x + routeForward.x * 1.5,
      y: finalPose.y - routeForward.z * 1.5,
    };
    recorder.stamps.push({ ...crossingPose, timeMs: finalTime });
    sampledPoses.push({ ...crossingPose, timeMs: finalTime });
  }
  // Prepend the countdown: stationary at the start line for 7 s, then the
  // recorded run shifted by the same lead-in (native replay clock semantics).
  const firstPose = recorder.stamps[0];
  const runtimeStamps = [];
  for (let t = 0; t < LEAD_IN_MS; t += 100) {
    runtimeStamps.push({ ...firstPose, timeMs: t, status: 0 });
  }
  for (const pose of recorder.stamps) {
    runtimeStamps.push({ ...pose, timeMs: pose.timeMs + LEAD_IN_MS });
  }
  // The headless body quaternion does not survive the KSV coordinate swap for
  // the replay camera; derive an upright yaw-only orientation from the path.
  for (let i = 0; i < runtimeStamps.length; i += 1) {
    const q = yawQuaternion(runtimeStamps, i);
    runtimeStamps[i].w = q.w;
    runtimeStamps[i].qx = q.x;
    runtimeStamps[i].qy = q.y;
    runtimeStamps[i].qz = q.z;
  }
  const stamps = runtimeStamps.map(encodeStamp);
  const playerName = "PPO KartSim";
  const equipment = {
    character: 2, kartPaint: 0, characterColor: 0, kart: 1587, plate: 0,
    goggle: 0, balloon: 0, equ2: 0, headband: 0, replay: 0, cane: 0, equ3: 0,
    apparel: 0, equ4: 0, plateText: "", startSlot: log.startSlot ?? 1, unknownPlayerFlag: 0,
    equ5: 0, equ6: 0, equ7: 0, equ8: 0, equ9: 0, equ10: 0, equ11: 0, equ12: 0,
  };
  const header = {
    headerVersion: 12, recordTitle: "", regionCode: 0, unknown1_1: 255,
    contestType: 9, playerNameHash: 0, unknown1_2: 0, recorderAccount: "",
    recorderName: playerName, recordingDateDays: 0, recordingDateTime: 0,
    recordChecksum: 0, isOfficial: false, description: "",
    trackName: log.track || "village_R01", unknown3: 0, bestTimeMs: Math.round(elapsed),
    contestImg: "", opaqueBlob: Uint8Array.of(0, 0, 0, 0), unknown6: 0,
    speed: 7, unknown7: 0,
    players: [{ playerName, clubName: "", equipment }],
    recordVersion: 12, records: [{ stamps }],
  };
  const bytes = encodeKsvFile(header, Z_CEILING, ksvCompression);
  return { bytes, stamps, header, sampledPoses, elapsed, env, world };
}

export function validateKsv(bytes, header, stamps, sampledPoses, track, lapTarget = 2, leadInMs = 0) {
  const decoded = decodeKsvFile(bytes, Z_CEILING, ksvCompression);
  const frames = decoded.records[0]?.stamps ?? [];
  if (frames.length !== stamps.length) throw new Error("decoded frame count mismatch");
  for (let i = 0; i < frames.length; i += 1) {
    if (frames[i].time !== stamps[i].time) throw new Error(`frame ${i} time mismatch`);
  }
  // Position error between the 100 ms ghost samples and the nearest decision pose.
  let maxError = 0;
  for (const frame of frames) {
    const stampMs = frame.time * 100 - leadInMs;
    let best = Infinity;
    for (const pose of sampledPoses) {
      if (Math.abs(pose.timeMs - stampMs) > 400) continue;
      const dx = pose.x - frame.x / G6;
      const dy = pose.y - frame.y / G6;
      const dz = pose.z - (frame.z / VD + WD);
      best = Math.min(best, Math.hypot(dx, dy, dz));
    }
    if (Number.isFinite(best)) maxError = Math.max(maxError, best);
  }
  // Replay the decoded ghost through the native route graph to compare the
  // crossing time recorded in the header with the 100 ms sampled ghost.
  let routeDeltaMs = null;
  if (track) {
    const ghost = {};
    const toRoute = (stamp) => ({
      x: stamp.x / G6, y: (stamp.z / VD + WD), z: -stamp.y / G6,
    });
    const first = toRoute(frames[0]);
    track.resetRouteState(ghost, first);
    let previous = first;
    for (const frame of frames) {
      const position = toRoute(frame);
      track.updateRoute(ghost, previous, position);
      previous = position;
      if (track.getRouteState(ghost).lap > lapTarget) {
        routeDeltaMs = frame.time * 100 - leadInMs - decoded.bestTimeMs;
        break;
      }
    }
  }
  return {
    decodeOk: true,
    routeCrossingDeltaMs: routeDeltaMs,
    frameCount: frames.length,
    firstTime: frames[0]?.time ?? null,
    lastTime: frames[frames.length - 1]?.time ?? null,
    headerMs: decoded.bestTimeMs,
    trackName: decoded.trackName,
    player: decoded.players[0]?.playerName ?? null,
    maxQuantizedPosError: maxError,
    statusOk: frames.every((frame) => Number.isInteger(frame.status)),
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const { bytes, header, stamps, sampledPoses, elapsed, env, world } = await buildKsv(log);
  const reportPath = outputPath.replace(/\.ksv$/i, ".validation.json");
  fs.mkdirSync(path.dirname(path.resolve(outputPath)), { recursive: true });
  if (!env.finished) {
    // The action log did not finish in a fresh environment. Refuse to write a
    // .ksv that the game could load as a fake record; the action log is kept
    // for debugging by the caller.
    const payload = {
      file: path.basename(outputPath), bytes: 0, finished: false,
      finishTimeMs: Math.round(elapsed), actions: log.actions.length,
      generatedAt: new Date().toISOString(),
    };
    fs.writeFileSync(reportPath, JSON.stringify(payload, null, 2));
    console.error(JSON.stringify(payload));
    process.exit(3);
  }
  fs.writeFileSync(outputPath, bytes);
  const report = validateKsv(bytes, header, stamps, sampledPoses, world.track, log.lapTarget ?? 2, LEAD_IN_MS);
  const payload = {
    file: path.basename(outputPath), bytes: bytes.length, finishTimeMs: Math.round(elapsed),
    ...report, generatedAt: new Date().toISOString(),
  };
  fs.writeFileSync(reportPath, JSON.stringify(payload, null, 2));
  console.log(JSON.stringify(payload));
}
