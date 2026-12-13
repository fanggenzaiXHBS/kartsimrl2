/**
 * Deterministic policy telemetry tracer.
 *
 * Replays an action log through the same KartSimEnv used by training and
 * writes one JSONL row per 32 ms decision plus a compact summary:
 *   t, lap, s, ds, speed, lateral, height, heading, yawRate, action,
 *   drift state, B44/B50, physicsState, nitro, gauge, instant gauge,
 *   wall rays, wallHit, event flags (nitro use/gain, gauge convert,
 *   instant activation, mini-boost, drift start/stop), reward components.
 *
 * usage:
 *   node --import ./env/register-raw.mjs --import tsx tools/trace-actions.mjs \
 *     exports/best_s2_01m41s92.actions.json data/telemetry/best_s2_01m41s92
 */
import fs from "node:fs";
import path from "node:path";
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv, DECISION_MS } from "../env/env.mjs";

const inputPath = process.argv[2];
const outPrefix = process.argv[3];
if (!inputPath || !outPrefix) {
  console.error("usage: trace-actions.mjs <actions.json> <out-prefix>");
  process.exit(2);
}
const log = JSON.parse(fs.readFileSync(inputPath, "utf8"));
const actions = log.actions ?? [];
const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const env = new KartSimEnv({ world, provider, seed: 1 });
env.reset({ mode: 3, spawn: log.spawn, seed: 1 });

fs.mkdirSync(path.dirname(outPrefix), { recursive: true });
const out = fs.createWriteStream(`${outPrefix}.jsonl`);
const rows = [];
const lapSplits = [];
let lastLap = 0;
let nitroUses = 0, nitroGains = 0, conversions = 0, instantActivations = 0;
let miniBoosts = 0, driftStarts = 0, wallTicks = 0;
let prevNitro = env.vehicle.state.nitro ?? 0;
let prevGauge = env.vehicle.runtime.instantGauge ?? 0;
let prevInstant = env.vehicle.runtime.instantAccelerationActive ? 1 : 0;
let prevState = env.vehicle.runtime.physicsState ?? 0;
let prevDrifting = env.vehicle.state.drifting ? 1 : 0;
let prevS = env.info().raceDistance;
const timeCost = Number(process.env.KART_TIME_COST_PER_SECOND ?? 0);

for (let i = 0; i < actions.length; i += 1) {
  if (env.finished || env.failed) break;
  const a = actions[i];
  const step = env.step(a);
  const info = env.info();
  const v = env.vehicle;
  const s = info.raceDistance;
  const ds = s - prevS;
  const nitro = v.state.nitro ?? 0;
  const gauge = v.mainGaugeRatio?.() ?? 0;
  const instantGauge = v.runtime.instantGauge ?? 0;
  const instant = v.runtime.instantAccelerationActive ? 1 : 0;
  const state = v.runtime.physicsState ?? 0;
  const drifting = v.state.drifting ? 1 : 0;
  const b44 = v.runtime.driftLifecycleB44 ?? 0;
  const b50 = v.runtime.driftLifecycleB50 ?? 0;
  const nitroUse = nitro < prevNitro - 1e-6 ? 1 : 0;
  const nitroGain = nitro > prevNitro + 1e-6 ? 1 : 0;
  const converted = step.info?.gaugeConverted ? 1 : 0;
  const instantStart = instant && !prevInstant ? 1 : 0;
  const miniBoost = state === 2 && prevState !== 2 ? 1 : 0;
  const driftStart = drifting && !prevDrifting ? 1 : 0;
  const driftStop = !drifting && prevDrifting ? 1 : 0;
  nitroUses += nitroUse; nitroGains += nitroGain; conversions += converted;
  instantActivations += instantStart; miniBoosts += miniBoost;
  driftStarts += driftStart;
  if (step.info?.wallHit) wallTicks += 1;
  if (info.lap > lastLap) {
    lapSplits.push({ lap: info.lap, t: env.nowMs });
    lastLap = info.lap;
  }
  const ray = env.obs ? Array.from(env.obs.slice(78, 85), (x) => +(x * 45).toFixed(2)) : [];
  const row = {
    t: env.nowMs, lap: info.lap, s: +s.toFixed(3), ds: +ds.toFixed(4),
    x: +v.body.position.x.toFixed(1), z: +v.body.position.z.toFixed(1),
    speed: +v.displaySpeedKmh().toFixed(2),
    lateral: +(step.info?.lateral ?? 0).toFixed(3),
    height: +(step.info?.height ?? 0).toFixed(3),
    headingSin: +env.obs[7].toFixed(4), headingCos: +env.obs[8].toFixed(4),
    slipSin: +env.obs[5].toFixed(4), slipCos: +env.obs[6].toFixed(4),
    yawRate: +(env.obs[4] * 10).toFixed(4),
    action: a, drift: drifting, b44: +b44.toFixed(4), b50: +b50.toFixed(4),
    physicsState: state, nitro, gauge: +gauge.toFixed(4),
    instantGauge: +instantGauge.toFixed(5), instantActive: instant,
    dual: state === 10 ? 1 : 0, mini: state === 2 ? 1 : 0,
    boostRemainingMs: state === 1 || state === 3 || state === 4 || state === 10
      ? +(v.runtime.stateRemainingMs ?? 0).toFixed(1) : 0,
    driftWindow: v.runtime.driftGaugeWindow ? 1 : 0,
    driftElapsed: +(v.runtime.driftGaugeElapsed ?? 0).toFixed(4),
    pendingGauge: +(v.runtime.pendingGauge ?? 0).toFixed(2),
    committedGauge: +(v.runtime.committedGauge ?? 0).toFixed(2),
    gaugeMax: +(v.tuning.driftMaxGauge ?? 0).toFixed(2),
    chargerActive: v.runtime.chargerActive ? 1 : 0,
    chargerRemainMs: v.runtime.chargerActive
      ? Math.max(0, (v.runtime.chargerExpiryMs ?? 0) - env.nowMs) : 0,
    animSlot: env.kartAnimation ? env.kartAnimation.state : -1,
    wallHit: step.info?.wallHit ? 1 : 0, wallTicks,
    nitroUse, nitroGain, converted, instantStart, miniBoost, driftStart, driftStop,
    reward: +(step.reward ?? 0).toFixed(4),
    rays: ray,
  };
  rows.push(row);
  out.write(JSON.stringify(row) + "\n");
  prevNitro = nitro; prevGauge = instantGauge; prevInstant = instant;
  prevState = state; prevDrifting = drifting; prevS = s;
}
out.end();

const speeds = rows.map((r) => r.speed);
const n = rows.length;

// Boost coverage: every maximal run of decisions without a running boost.
// noNitro counts only the nitro / dual states (3/4/10); noBoost also accepts
// the start booster (1) and the drift-exit mini boost (2). This is the metric
// to watch for "the whole lap is under nitro" — throttle releases cancel a
// running booster (forward-up clears physicsState 0..12), so nominal
// 26 x 3112 ms does not imply 81 s of coverage.
const NO_NITRO_STATES = new Set([3, 4, 10]);
const NO_BOOST_STATES = new Set([1, 2, 3, 4, 10]);
const TRACK_LAP_LENGTH = provider.lapLength;
const TRACK_SECTIONS_EXACT = world.lapPath.path.map((entry) => ({
  index: entry.index, start: entry.start, length: entry.length,
}));
const TRACK_SECTIONS = TRACK_SECTIONS_EXACT.map((entry) => ({
  index: entry.index,
  start: +entry.start.toFixed(1),
  length: +entry.length.toFixed(1),
}));
const TRACK_SECTORS = 20;
const lapLocal = (s) => ((s % TRACK_LAP_LENGTH) + TRACK_LAP_LENGTH) % TRACK_LAP_LENGTH;
const lapOf = (s) => Math.floor(s / TRACK_LAP_LENGTH) + 1;
function sectionAt(s) {
  const d = lapLocal(s);
  const entry = TRACK_SECTIONS_EXACT.find((e) =>
    d >= e.start - 1e-6 && d < e.start + e.length - 1e-6);
  return entry ? entry.index : -1;
}
const sectorAt = (s) => Math.min(TRACK_SECTORS - 1,
  Math.floor(lapLocal(s) / TRACK_LAP_LENGTH * TRACK_SECTORS)) + 1;
function meanAbsCurvature(s0, s1) {
  const a = lapLocal(s0);
  const span = (((lapLocal(s1) - a) % TRACK_LAP_LENGTH) + TRACK_LAP_LENGTH) % TRACK_LAP_LENGTH;
  if (span > TRACK_LAP_LENGTH / 2) return null;
  let total = 0, count = 0;
  for (let d = 0; d <= span; d += 5) {
    try { total += Math.abs(provider.sample(lapLocal(a + d)).curvature ?? 0); count += 1; }
    catch (error) { /* leave the sample out */ }
  }
  return count ? total / count : null;
}
function boostCoverage(activeStates) {
  const gaps = [];
  let start = -1;
  for (let i = 0; i < n; i += 1) {
    const active = activeStates.has(rows[i].physicsState);
    if (!active && start < 0) start = i;
    else if (active && start >= 0) { gaps.push([start, i - 1]); start = -1; }
  }
  if (start >= 0) gaps.push([start, n - 1]);
  const gapRows = gaps.map(([a, b]) => {
    const s0 = rows[a].s, s1 = rows[b].s;
    const curvature = meanAbsCurvature(s0, s1);
    return {
      startS: +s0.toFixed(1), endS: +s1.toFixed(1),
      startX: rows[a].x, startZ: rows[a].z, endX: rows[b].x, endZ: rows[b].z,
      startT: +Math.max(0, rows[a].t - DECISION_MS).toFixed(0),
      endT: +rows[b].t.toFixed(0),
      sec: +(((b - a + 1) * DECISION_MS) / 1000).toFixed(3),
      startLap: lapOf(s0), endLap: lapOf(s1),
      startSection: sectionAt(s0), endSection: sectionAt(s1),
      startSector: sectorAt(s0), endSector: sectorAt(s1),
      meanAbsCurvature: curvature === null ? null : +curvature.toFixed(4),
      kind: curvature === null ? "mixed" : curvature < 0.01 ? "straight" : "corner",
    };
  });
  const gapMs = gaps.reduce((a, [x, y]) => a + (y - x + 1) * DECISION_MS, 0);
  return {
    totalSec: +(gapMs / 1000).toFixed(3),
    count: gaps.length,
    gaps: gapRows,
  };
}

const summary = {
  source: path.resolve(inputPath),
  decisionMs: DECISION_MS,
  timeCostPerSecond: timeCost,
  finished: env.finished, failed: env.failed, failReason: env.failReason,
  finishTimeMs: env.finishTimeMs, decisions: n, simMs: n * DECISION_MS,
  lapSplits,
  boostCoverage: {
    nitro: boostCoverage(NO_NITRO_STATES),
    any: boostCoverage(NO_BOOST_STATES),
  },
  track: { lapLength: +TRACK_LAP_LENGTH.toFixed(3), sectors: TRACK_SECTORS, sections: TRACK_SECTIONS },
  avgSpeed: +(speeds.reduce((a, b) => a + b, 0) / Math.max(1, n)).toFixed(2),
  maxSpeed: Math.max(0, ...speeds),
  fracSpeedOver: {
    over240: +(speeds.filter((v) => v > 240).length / Math.max(1, n)).toFixed(3),
    over270: +(speeds.filter((v) => v > 270).length / Math.max(1, n)).toFixed(3),
    over290: +(speeds.filter((v) => v > 290).length / Math.max(1, n)).toFixed(3),
  },
  fracDrifting: +(rows.filter((r) => r.drift).length / Math.max(1, n)).toFixed(3),
  fracDual: +(rows.filter((r) => r.dual).length / Math.max(1, n)).toFixed(3),
  fracMini: +(rows.filter((r) => r.mini).length / Math.max(1, n)).toFixed(3),
  fracDriftWindow: +(rows.filter((r) => r.driftWindow).length / Math.max(1, n)).toFixed(3),
  throttleReleases: rows.filter((r) => r.action[1] !== 0).length,
  fracInstantActive: +(rows.filter((r) => r.instantActive).length / Math.max(1, n)).toFixed(3),
  meanAbsLateral: +(rows.reduce((a, r) => a + Math.abs(r.lateral), 0) / Math.max(1, n)).toFixed(2),
  maxAbsLateral: +Math.max(0, ...rows.map((r) => Math.abs(r.lateral))).toFixed(2),
  nitroUses, nitroGains, conversions, instantActivations, miniBoosts,
  driftStarts, wallTicks,
};
fs.writeFileSync(`${outPrefix}.summary.json`, JSON.stringify(summary, null, 2));
console.log(JSON.stringify(summary, null, 2));
