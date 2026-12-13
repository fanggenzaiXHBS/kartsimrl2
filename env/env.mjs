/**
 * Headless KartSim environment: 16 or 32 ms decisions over 4 or 8 native 4 ms
 * updates (each update runs the native 2 ms physics substeps).
 *
 * Native physics, native input accumulator, native route graph and native
 * collision/route surfaces are used unchanged. Rendering and audio are absent.
 *
 * The decision interval is selected with KART_DECISION_MS (default 32).
 */
import fs from "node:fs";
import { applyAction, createInput, normalizeAction } from "./action.mjs";
import { ObservationBuilder, OBS_DIM, OBS_STACK_LAGS } from "./observation.mjs";
import { SURFACE_RAIL, SURFACE_OTHER } from "./provider.mjs";
import { KartAnimationSlotMachine, advanceKartAnimation } from "./kart-animation.mjs";

const REQUESTED_DECISION_MS = Number(process.env.KART_DECISION_MS ?? 32);
if (!Number.isInteger(REQUESTED_DECISION_MS) || REQUESTED_DECISION_MS <= 0 ||
    REQUESTED_DECISION_MS % 4 !== 0) {
  throw new Error(`KART_DECISION_MS must be a positive multiple of 4; got ${process.env.KART_DECISION_MS}`);
}

export const DECISION_MS = REQUESTED_DECISION_MS;
// One environment "frame" (the browser's driving loop iteration). The native
// vehicle integrates in 2 ms slices whatever the frame time, so the frame
// length only decides how often the input is re-sampled and how often the
// per-frame work runs (animation slot, mode inventory, route pass). The
// original 60 fps client ran that loop at 16 ms; the dev build and this port
// default to 4 ms.
const REQUESTED_UPDATE_MS = Number(process.env.KART_UPDATE_MS ?? 4);
if (!Number.isInteger(REQUESTED_UPDATE_MS) || REQUESTED_UPDATE_MS <= 0 ||
    REQUESTED_UPDATE_MS % 2 !== 0 || REQUESTED_DECISION_MS % REQUESTED_UPDATE_MS !== 0) {
  throw new Error(`KART_UPDATE_MS must be a positive even divisor of the decision interval; got ${process.env.KART_UPDATE_MS}`);
}
export const UPDATE_MS = REQUESTED_UPDATE_MS;
export const UPDATES_PER_DECISION = DECISION_MS / UPDATE_MS;
/** Width of one telemetry sector in route metres. */
export const TELEMETRY_SECTOR_M = 100;
export const DT_SECONDS = DECISION_MS / 1000;

const START_WINDOW_MS = 1200;
// Native solo grid: the local kart is placed in slot 1 (offset -2 along
// body.right); slot 0 is the bare start frame. The benchmark's recorded
// configuration uses startSlot 0, so allow matching it for evaluation.
const DEFAULT_START_SLOT = (() => {
  const raw = process.env.KART_START_SLOT;
  const value = Number(raw);
  return raw !== undefined && Number.isInteger(value) && value >= 0 ? value : 1;
})();

function slotOffset(slot) {
  const e = (slot & 1) !== 0 ? -((slot >> 1) + 1) : (slot >> 1);
  return e * 2;
}
const RACE_TIME_LIMIT_MS = 240_000;
const STALL_LIMIT_MS = 8_000;
const AIR_LIMIT_MS = 3_000;

// Training-only spawn curriculum: bias a fraction of mode-2 mid-track spawns
// into a local track window (metres within a lap). Physics and evaluation
// spawns are untouched.
function parseWindows(raw) {
  if (!raw) return [];
  return raw.split(",").map((part) => part.split(":").map(Number))
    .filter(([start, end]) => Number.isFinite(start) && Number.isFinite(end) && end > start)
    .map(([start, end]) => ({ start, end }));
}
function parseRange(raw, fallback) {
  if (!raw) return fallback;
  const [lo, hi] = raw.split(":").map(Number);
  return Number.isFinite(lo) && Number.isFinite(hi) && hi >= lo ? [lo, hi] : fallback;
}
// KART_SPAWN_BIAS: one or more "start:end" windows (metres within a lap) whose
// spawns carry the resources of KART_SPAWN_BIAS_GAUGE / _NITRO / _INSTANT
// ("lo:hi" ranges) - e.g. long corners with an almost full gauge.
// KART_SPAWN_POOR_BIAS: windows where spawns carry nothing at all (straights).
const SPAWN_BIAS = parseWindows(process.env.KART_SPAWN_BIAS);
const SPAWN_POOR_BIAS = parseWindows(process.env.KART_SPAWN_POOR_BIAS);
const SPAWN_BIAS_FRAC = Math.min(1, Math.max(0,
  Number(process.env.KART_SPAWN_BIAS_FRAC ?? 0.5) || 0));
const SPAWN_BIAS_GAUGE = parseRange(process.env.KART_SPAWN_BIAS_GAUGE, [0, 0.8]);
const SPAWN_BIAS_NITRO = parseRange(process.env.KART_SPAWN_BIAS_NITRO, [0, 2]);
const SPAWN_BIAS_INSTANT = parseRange(process.env.KART_SPAWN_BIAS_INSTANT, [0, 0.6]);

// Training-only spawn speed model. The native route distance stalls for about
// a second at three "route compression" gaps per lap, so a mid-track spawn
// cannot ask the route for the speed a kart really has there. Instead the
// spawn samples a speed profile measured from our own policy's telemetry
// (tools/speed-profile.py): profile(s) + Gaussian noise, clamped.
const SPAWN_SPEED_PROFILE = (() => {
  const path = process.env.KART_SPAWN_SPEED_PROFILE;
  if (!path) return null;
  const data = JSON.parse(fs.readFileSync(path, "utf8"));
  const speeds = Float32Array.from(data.speeds);
  if (!speeds.length) return null;
  return { speeds, step: Number(data.step) || 10 };
})();
const SPAWN_SPEED_SIGMA = Number(process.env.KART_SPAWN_SPEED_SIGMA ?? 6) || 0;
// With a speed profile the range only has to keep the kart on the road
// (20-90 m/s); without one it is the legacy uniform 22-64 m/s (79-230 km/h).
const SPAWN_SPEED_MIN = Number(process.env.KART_SPAWN_SPEED_MIN ?? (SPAWN_SPEED_PROFILE ? 20 : 22));
const SPAWN_SPEED_MAX = Number(process.env.KART_SPAWN_SPEED_MAX ?? (SPAWN_SPEED_PROFILE ? 90 : 64));
// Fraction of mid-track spawns that start with no nitro at all (the policy
// has to earn its boosters), and the probabilities of 1 / 2 free slots for
// the rest. The old default was a uniform 0-2 slots.
const SPAWN_POOR_FRAC = Math.min(1, Math.max(0,
  Number(process.env.KART_SPAWN_POOR_FRAC ?? 0)));
const SPAWN_NITRO_P1 = Number(process.env.KART_SPAWN_NITRO_P1 ?? 0.5);
const SPAWN_NITRO_P2 = Number(process.env.KART_SPAWN_NITRO_P2 ?? 0.5);
// Share of training episodes that start from the official start line (mode 2).
// Mid-track spawns cannot restore a running booster or a drift, so only the
// start-line episodes are on-distribution for a race; the old default was 0.25.
const SPAWN_START_FRAC = Math.min(1, Math.max(0,
  Number(process.env.KART_SPAWN_START_FRAC ?? 0.25)));
// Half-width of the lateral spawn band as a fraction of the usable road.
const SPAWN_LANE_SPREAD = Math.min(1, Math.max(0,
  Number(process.env.KART_SPAWN_LANE_SPREAD ?? 0.8)));
// Grid slot of training start spawns: 0 (legacy), 1, or "random" (0/1). The
// perturbed-start evaluation uses both slots, so a run that only ever trains
// slot 0 lets the slot-1 start drift.
const SPAWN_START_SLOT = (() => {
  const value = (process.env.KART_SPAWN_START_SLOT ?? "0").trim();
  return value === "random" ? "random" : value === "1" ? 1 : 0;
})();

// Reward progress. The native route distance is the canonical progress (it
// defines the lap), but it has two artefacts:
//   1. it only advances when the kart crosses a route gate (~9.6 m apart), so
//      one decision in eight gets a +2 m burst and the rest get 0 - a
//      position-locked sawtooth in every advantage;
//   2. it stalls completely for 1.0-1.4 s at three "route compression" gaps
//      per lap (~110 m of road that the route graph does not cover).
// The reward therefore (a) adds the kart's projected displacement while the
// route is stalled, scaled to route metres so the tuned time cost c keeps its
// meaning, and (b) averages progress over a causal ~200 ms window (the window
// remainder is flushed into the terminal reward, so totals are exact).
// KART_REWARD_ROUTE=1 restores the raw route-distance reward.
const REWARD_ROUTE = process.env.KART_REWARD_ROUTE === "1";
// KART_REWARD_TIMEGO=1 is potential-based shaping with Phi = remaining route
// distance, r' = r + Phi(s') - Phi(s) (Phi = 0 at a terminal state). The
// optimal policy is unchanged, but the return of a finished race becomes
// -c*T instead of D - c*T, so the critic predicts time-to-go instead of a
// value dominated by the known remaining distance. Use it with gamma = 1:
// the per-step reward is then exactly -c*dt.
const REWARD_TIMEGO = process.env.KART_REWARD_TIMEGO === "1";
// A failed episode loses the distance it still had to go. Uncapped that is up
// to a full race (6,900 m), a few such samples then dominate the critic's
// squared error; the cap (reward metres, 10 m = 1 s) keeps a DNF worth 30 s.
const TIMEGO_FAIL_CAP = Math.max(0, Number(process.env.KART_TIMEGO_FAIL_CAP ?? 300) || 0);
const REWARD_WINDOW_MS = Number(process.env.KART_REWARD_WINDOW_MS ?? 200);
const STALL_METRES = 20; // road covered without route progress = a gap, not a gate
// Stage-1 skill weights. Both reward an outcome, never a key press:
// KART_GAUGE_BONUS scales the per-new-nitro/conversion term (default 100);
// KART_MINI_BONUS pays each real physicsState-2 activation (the mini boost
// actually happened, whether it came from Shift/drift timing or anything else).
const GAUGE_BONUS = Math.max(0, Number(process.env.KART_GAUGE_BONUS ?? 100) || 0);
const MINI_BONUS = Math.max(0, Number(process.env.KART_MINI_BONUS ?? 0) || 0);
// Opt-in training-time collision shaping: reward metres subtracted per 16 ms
// decision that contains a wall contact. Default 0 keeps the record eval
// result-only; the beach drift curriculum turns it on for robustness.
const WALL_PENALTY = Math.max(0, Number(process.env.KART_WALL_PENALTY ?? 0) || 0);

// Action mask ("the actor's rail"). One mask is used for sampling, the PPO
// update, evaluation and exploration. All three rails are opt-in because
// they change the previous-action one-hot the policy was trained on:
//
//  - KART_MASK_NITRO=1 / KART_MASK_INSTANT=1: the impulse keys are only
//    offered when the game would accept the press. Measured on the 1:37.264
//    policy this costs 6-33 s per race before retraining (the policy uses the
//    spam bits as context), so it is only for runs that start with it.
//  - KART_MASK_BOOST=1: no throttle lift while a booster has more than
//    KART_MASK_BOOST_MS left. Measured: 137 s mean / 136 wall ticks (the lift
//    is a steering-envelope primitive in tight corners) - keep it off.
const MASK_BOOST = process.env.KART_MASK_BOOST === "1";
const MASK_BOOST_MS = Number(process.env.KART_MASK_BOOST_MS ?? 550);
const MASK_NITRO = process.env.KART_MASK_NITRO === "1";
const MASK_INSTANT = process.env.KART_MASK_INSTANT === "1";

// Training-only boost curriculum: a fraction of mid-track spawns start with
// full instant gauge / nitro slots so the policy gets repeated practice using
// boost resources. Evaluation spawns are untouched.
const SPAWN_BOOST = (() => {
  const raw = process.env.KART_SPAWN_BOOST_FRAC;
  if (raw === undefined) return null;
  const frac = Number(raw);
  if (!Number.isFinite(frac) || frac <= 0) return null;
  return {
    frac: Math.min(1, frac),
    instant: Math.min(1, Math.max(0, Number(process.env.KART_SPAWN_INSTANT ?? 1))),
    gauge: Math.min(1, Math.max(0, Number(process.env.KART_SPAWN_GAUGE ?? 0.85))),
    nitro: Math.min(3, Math.max(0, Number(process.env.KART_SPAWN_NITRO ?? 3))),
  };
})();

/** Small deterministic PRNG so episode spawns are reproducible. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class KartSimEnv {
  constructor({ world, provider, seed = 1, gaugeBonus = true,
                timeCostPerSecond = Number(process.env.KART_TIME_COST_PER_SECOND ?? 0) }) {
    this.world = world;
    this.provider = provider;
    this.lapTarget = world.lapTarget;
    this.lapLength = provider.lapLength;
    this.obsBuilder = new ObservationBuilder({ track: world.track, provider,
      lapTarget: world.lapTarget });
    this.rewardGaugeBonus = gaugeBonus;
    this.timeCostPerSecond = Number(timeCostPerSecond) || 0;
    // Real driven length of one lap: the lap path skips ~315 m of road at the
    // route compression gaps. Progress is scaled back to route metres.
    let realLapLength = provider.lapLength;
    if (!REWARD_ROUTE) {
      realLapLength = 0;
      const n = provider.count;
      let prev = provider.sample(0).position;
      for (let i = 1; i <= n; i += 1) {
        const p = provider.sample((i * provider.lapLength) / n).position;
        realLapLength += Math.hypot(p.x - prev.x, p.y - prev.y, p.z - prev.z);
        prev = p;
      }
    }
    this.realLapLength = realLapLength;
    this.progressScale = provider.lapLength / realLapLength;
    this.rewardWindowSize = REWARD_ROUTE ? 1
      : Math.max(1, Math.round(REWARD_WINDOW_MS / DECISION_MS));
    this.progressWindow = new Float64Array(this.rewardWindowSize);
    this.rng = mulberry32(seed);
    this.seed = seed >>> 0;
    this.episode = 0;
    this.vehicle = null;
    this.input = null;
    this.kartAnimation = new KartAnimationSlotMachine();
    this.previousAction = [0, 1, 0, 0, 0]; // neutral: no direction, throttle released
    this.nowMs = 0;
    this.obsBaseDim = this.obsBuilder.values.length;
    this.obsStackLags = OBS_STACK_LAGS;
    this.obsHistory = [];
    this.obs = new Float32Array(OBS_DIM);
    this.reset({ mode: 0, seed });
  }

  /**
   * Push the freshly-built base observation and assemble the wire frame.
   * KART_OBS_STACK="0,8,32" repeats the same 88 values at 1, 8 and 32
   * decisions ago; with no stack the base observation is the frame.
   */
  buildStackedObs() {
    const base = this.obsBuilder.values;
    if (this.obsStackLags.length === 0) {
      this.obs.set(base);
      return this.obs;
    }
    this.obsHistory.push(Float32Array.from(base));
    const maxLag = Math.max(...this.obsStackLags);
    while (this.obsHistory.length > maxLag + 1) this.obsHistory.shift();
    for (let frame = 0; frame < this.obsStackLags.length; frame += 1) {
      const lag = this.obsStackLags[frame];
      const index = Math.max(0, this.obsHistory.length - 1 - lag);
      this.obs.set(this.obsHistory[index], frame * this.obsBaseDim);
    }
    return this.obs;
  }

  disposeVehicle() {
    if (this.vehicle) this.world.track.routeStates?.delete(this.vehicle);
    this.vehicle = null;
  }

  /** One episode's spawn description: race distance (m), lane offset, speed, nitro. */
  sampleSpawn(mode) {
    // Mode 2 is the training distribution: SPAWN_START_FRAC official start, the
    // rest mid-track. Mode 1 is a forced start (evaluation), mode 0 a forced
    // mid-track spawn.
    if (mode === 2) mode = this.rng() < SPAWN_START_FRAC ? 1 : 0;
    if (mode === 1) {
      const lane = SPAWN_START_SLOT === "random" ? (this.rng() < 0.5 ? 1 : 0) : SPAWN_START_SLOT;
      // reset() places the kart from `startSlot`; without it every training
      // start went to DEFAULT_START_SLOT and KART_SPAWN_START_SLOT did nothing.
      return { kind: "start", s: 0, lane, speed: 0, nitro: 0, instant: 0,
        gauge: 0, startWindow: true, lap: 0, startSlot: lane };
    }
    const rng = this.rng;
    const lapLength = this.lapLength;
    const total = lapLength * this.lapTarget;
    // Training curriculum: some mid-track spawns start in the local window
    // where the current policy loses route progress. Evaluation never uses
    // mode 2, so its start-line spawn is unchanged.
    // Resource-poor spawns (every booster has to be earned) come from the
    // poor windows when those are configured, otherwise from anywhere.
    const poorSpawn = rng() < SPAWN_POOR_FRAC;
    const poorWindows = SPAWN_POOR_BIAS.length ? SPAWN_POOR_BIAS : null;
    const biasWindow = poorSpawn && poorWindows
      ? poorWindows[Math.floor(rng() * poorWindows.length)]
      : (!poorSpawn && SPAWN_BIAS.length && rng() < SPAWN_BIAS_FRAC
        ? SPAWN_BIAS[Math.floor(rng() * SPAWN_BIAS.length)] : null);
    const biasLap = biasWindow ? (rng() < 0.5 ? 0 : 1) : 0;
    let s = 0;
    let centre = null;
    for (let attempt = 0; attempt < 12; attempt += 1) {
      // Keep a little margin around the start line and avoid rail/warp sections.
      if (biasWindow) {
        const localBias = biasWindow.start + rng() * (biasWindow.end - biasWindow.start);
        s = Math.min(total - 20, Math.max(20, localBias + biasLap * lapLength));
      } else {
        s = 20 + rng() * (total - 40);
      }
      const local = ((s % lapLength) + lapLength) % lapLength;
      centre = this.provider.sample(local);
      if (centre.surface !== SURFACE_RAIL && centre.surface !== SURFACE_OTHER) break;
    }
    const width = Math.max(2, Math.min(centre.leftWidth, centre.rightWidth));
    const lane = (rng() * 2 - 1) * Math.max(0, width - 1.6) * SPAWN_LANE_SPREAD;
    let speed;
    if (SPAWN_SPEED_PROFILE) {
      // Measured speed at this point of the lap plus Gaussian noise.
      const table = SPAWN_SPEED_PROFILE;
      const local = ((s % lapLength) + lapLength) % lapLength;
      const index = Math.min(table.speeds.length - 1, Math.floor(local / table.step));
      const u1 = Math.max(1e-9, rng());
      const u2 = rng();
      const gauss = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      speed = Math.min(SPAWN_SPEED_MAX, Math.max(SPAWN_SPEED_MIN,
        table.speeds[index] + gauss * SPAWN_SPEED_SIGMA));
    } else {
      speed = SPAWN_SPEED_MIN + rng() * (SPAWN_SPEED_MAX - SPAWN_SPEED_MIN);
    }
    const boostSpawn = SPAWN_BOOST && rng() < SPAWN_BOOST.frac;
    let nitro;
    let instant;
    let gauge;
    if (boostSpawn) {
      nitro = SPAWN_BOOST.nitro;
      instant = SPAWN_BOOST.instant;
      gauge = SPAWN_BOOST.gauge;
    } else if (poorSpawn) {
      // Resource-poor spawn: every booster has to be earned by drifting.
      nitro = 0;
      instant = 0;
      gauge = 0;
    } else if (biasWindow) {
      const pick = ([lo, hi]) => lo + rng() * (hi - lo);
      nitro = Math.min(3, Math.floor(pick(SPAWN_BIAS_NITRO) + 1e-9 + 0.999999));
      instant = Math.min(1, pick(SPAWN_BIAS_INSTANT));
      gauge = Math.min(1, pick(SPAWN_BIAS_GAUGE));
    } else {
      const roll = rng();
      nitro = roll < SPAWN_NITRO_P1 ? 1 : roll < SPAWN_NITRO_P1 + SPAWN_NITRO_P2 ? 2 : 0;
      instant = rng() * 0.6;
      gauge = rng() * 0.8;
    }
    return { kind: "mid", s, lane, speed, nitro, instant, gauge,
      startWindow: false, lap: Math.floor(s / lapLength) + 1 };
  }

  reset(options = {}) {
    const mode = options.mode ?? 0;
    if (Number.isFinite(options.seed)) {
      this.rng = mulberry32(options.seed >>> 0);
      this.seed = options.seed >>> 0;
    }
    const spawn = options.spawn ?? this.sampleSpawn(mode);
    this.spawn = spawn;
    this.episode += 1;
    this.disposeVehicle();
    const world = this.world;
    const vehicle = world.createVehicle();
    this.vehicle = vehicle;
    this.input = createInput();
    this.kartAnimation.reset();
    this.obsBuilder.reset?.();
    vehicle.setAnimationSlot?.(0);
    this.previousAction = [0, 1, 0, 0, 0];
    this.nowMs = 0;
    this.raceStartMs = 0;
    this.startWindowUntilMs = spawn.startWindow ? START_WINDOW_MS : 0;
    this.totalWallTicks = 0;
    this.totalBoostUses = 0;
    this.gaugeFullEvents = 0;
    this.totalInstantUses = 0;
    this.totalGaugeGenerated = 0;
    this.totalGaugeWasted = 0;
    this.instantWasActive = false;
    this.progressWindow.fill(0);
    this.progressWindowCount = 0;
    this.progressWindowSum = 0;
    this.stallProgress = 0;
    this.inGap = false;
    this.finished = false;
    this.failed = false;
    this.failReason = "";
    this.finishTimeMs = 0;
    this.bestDistance = -Infinity;
    this.lastStepDistance = 0;
    this.lastProgressMs = 0;
    this.airborneSinceMs = -1;
    this.lateralOffSinceMs = -1;
    this.steps = 0;
    // Per-episode telemetry, read by episodeSummary() when the episode ends.
    const sectorCount = Math.ceil((this.lapLength * this.lapTarget) / TELEMETRY_SECTOR_M) + 1;
    this.tele = {
      stateSteps: {}, driftSteps: 0, instantSteps: 0, wallSteps: 0,
      minis: 0, lifts: 0, driftStarts: 0,
      lastPs: -1, lastThrottle: 0, lastDriftKey: 0,
      sectorSteps: new Array(sectorCount).fill(0),
      sectorSpeedSum: new Array(sectorCount).fill(0),
      sectorMin: new Array(sectorCount).fill(Infinity),
      sectorWalls: new Array(sectorCount).fill(0),
      sectorState: new Array(sectorCount).fill(null),
    };

    const lapLength = this.lapLength;
    if (spawn.kind === "start") {
      // Native solo placeAtStart: start frame + body.right * slotOffset(slot),
      // then snap to the ground and reset the route at the grid slot.
      const slot = spawn.startSlot ?? DEFAULT_START_SLOT;
      const offset = slotOffset(slot);
      const body = vehicle.body;
      body.position.x = Math.fround(body.position.x + body.right.x * offset);
      body.position.y = Math.fround(body.position.y + body.right.y * offset);
      body.position.z = Math.fround(body.position.z + body.right.z * offset);
      const ground = world.track.rayQuery(
        { x: body.position.x, y: body.position.y + 10, z: body.position.z },
        { x: 0, y: -100, z: 0 }, false);
      if (ground?.point) body.position.y = ground.point.y;
      // Lap 0 at the line; the first crossing (a few cm in) starts lap 1 and
      // the native rule ends the race when lap > lapTarget.
      world.track.resetRouteState(vehicle, body.position);
      vehicle.state.trackProgress = world.track.getRouteState(vehicle).distance;
    } else {
      const local = ((spawn.s % lapLength) + lapLength) % lapLength;
      const frame = world.frameAtDistance(local);
      vehicle.resetFromRouteFrame(frame);
      world.track.resetRouteState(vehicle, vehicle.body.position);
      const base = world.track.getRouteState(vehicle);
      const centre = this.provider.sample(local);
      const laneClient = {
        x: centre.position.x + centre.right.x * spawn.lane,
        y: centre.position.y + centre.right.y * spawn.lane,
        z: centre.position.z + centre.right.z * spawn.lane,
      };
      // Re-anchor the pose on the lane offset, then rebuild the route state
      // at the sampled race distance.
      vehicle.body.position.x = laneClient.x;
      vehicle.body.position.y = laneClient.y;
      vehicle.body.position.z = laneClient.z;
      world.track.routeStates.set(vehicle, {
        ...base,
        section: frame.section,
        lap: spawn.lap,
        localDistance: frame.localDistance,
        completedDistance: spawn.s - frame.localDistance,
        distance: spawn.s,
      });
      vehicle.state.trackProgress = spawn.s;
      this.bestDistance = spawn.s;
      if (spawn.speed > 0) {
        const v = spawn.speed;
        vehicle.body.linearVelocity.x = vehicle.body.forward.x * v;
        vehicle.body.linearVelocity.y = vehicle.body.forward.y * v;
        vehicle.body.linearVelocity.z = vehicle.body.forward.z * v;
      }
    }

    // Nitro inventory and gauge configuration ("带速带气起步").
    const slots = vehicle.runtime.speedSlots;
    if (slots) {
      for (let i = 0; i < slots.length; i += 1) slots[i] = i < spawn.nitro ? 6 : -1;
      for (let i = 0; i < vehicle.runtime.speedSlotDisabled.length; i += 1) {
        vehicle.runtime.speedSlotDisabled[i] = false;
      }
      vehicle.state.nitro = vehicle.runtime.speedSlots.filter((slot) => slot === 6).length;
    }
    const gaugeMax = Math.max(1, vehicle.tuning.driftMaxGauge);
    vehicle.runtime.committedGauge = Math.fround(spawn.gauge * gaugeMax);
    vehicle.runtime.pendingGauge = 0;
    vehicle.runtime.instantGauge = Math.fround(spawn.instant * vehicle.tuning.instAccelGaugeLength);
    vehicle.updatePublicGauge?.();
    vehicle.cacheDisplaySpeed?.();
    vehicle.syncPresentationFields();

    // The browser's 7 s countdown probes the wheels before the first decision.
    // Without these two probe frames the reset observation reports
    // wheels.grounded=false and no road descriptor, which changes the policy's
    // first action; the car itself does not move at zero input/speed. Only the
    // official start has this countdown; mid-track training spawns are unchanged.
    if (spawn.kind === "start") {
      vehicle.update?.(4, this.input.snapshot(), world.track);
      vehicle.update?.(8, this.input.snapshot(), world.track);
      vehicle.synchronizeClock?.(0);
    }

    this.lastStepDistance = Math.max(0, this.world.track.getRouteState(vehicle).distance);
    this.bestDistance = this.lastStepDistance;
    this.obsHistory = [];
    this.obsBuilder.build({
      vehicle, previousAction: this.previousAction, startWindowRemainingMs: this.startWindowMs(),
      nowMs: this.nowMs,
    });
    this.buildStackedObs();
    return { obs: this.obs, info: this.info() };
  }

  startWindowMs() {
    return Math.max(0, this.startWindowUntilMs - this.nowMs);
  }

  /**
   * Route intervals [a, b] (lap-local metres) where consecutive centreline
   * samples are far apart: the route compression gaps, where one metre of
   * route distance covers 9-110 m of road.
   */
  gapIntervals() {
    if (this._gapIntervals) return this._gapIntervals;
    const step = this.provider.step ?? 1;
    const count = Math.floor(this.lapLength / step);
    const gaps = [];
    let prev = this.provider.sample(0).position;
    for (let i = 1; i <= count; i += 1) {
      const cur = this.provider.sample(i * step).position;
      if (Math.hypot(cur.x - prev.x, cur.z - prev.z) > 5 * step) {
        gaps.push([(i - 1) * step, i * step]);
      }
      prev = cur;
    }
    this._gapIntervals = gaps;
    return gaps;
  }

  /**
   * Track frame for the off-track test. Normally the centreline sample at the
   * kart's route distance. Inside a compression gap that sample is a point on
   * the chord between two samples and can be tens of metres ahead of or behind
   * the kart, so the lateral offset against it is meaningless (a kart in the
   * middle of the road reads as 15 m off the centre): use the centreline
   * sample nearest to the kart's actual position instead. Outside the gaps
   * this returns exactly what it returned before.
   */
  roadFrame(raceDistance, position) {
    const local = ((raceDistance % this.lapLength) + this.lapLength) % this.lapLength;
    for (const [a, b] of this.gapIntervals()) {
      if (local >= a - 0.01 && local <= b + 0.01) {
        let best = null;
        for (let s = a - 1; s <= b + 1 + 1e-9; s += 0.5) {
          const c = this.provider.sample(s);
          const d = Math.hypot(position.x - c.position.x, position.y - c.position.y,
            position.z - c.position.z);
          if (!best || d < best.d) best = { d, c };
        }
        return best.c;
      }
    }
    return this.provider.sample(raceDistance);
  }

  step(rawAction) {
    const vehicle = this.vehicle;
    const track = this.world.track;
    const action = normalizeAction(rawAction);
    // The observation's start-window feature lasts 1200 ms, but the browser
    // only routes a forward edge through startRaceBooster inside
    // TimeAttackLifecycle.isStartBoosterWindow: startAtMs +/- 100 ms.
    // Using the 1200 ms observation window here let the headless env grant
    // extra start boosters on re-presses, which the browser never applies.
    const startBoosterWindow = this.startWindowUntilMs > 0 &&
      this.nowMs >= this.raceStartMs - 100 &&
      this.nowMs <= this.raceStartMs + 100;
    const nitroBefore = vehicle.state.nitro ?? 0;

    applyAction({
      vehicle, input: this.input, previousAction: this.previousAction, action,
      nowMs: this.nowMs, startBoosterWindow, effects: null,
    });
    this.previousAction = action;

    let wallHit = false;
    let converted = false;
    const position = vehicle.body.position;
    const before = { x: position.x, y: position.y, z: position.z };
    // Gap direction: the centreline tangent at the kart's route position. In a
    // route compression gap the route distance stalls, so the tangent is the
    // one at the gap entrance; the road there is straight.
    const routeBefore = track.getRouteState(vehicle);
    const tangent = this.provider.sample(Math.max(0, routeBefore.distance)).forward;
    const gaugeCap = Math.max(1, vehicle.tuning.driftMaxGauge);
    let gapProgress = 0;
    let gaugeGenerated = 0;
    let gaugeWasted = 0;
    let gaugeWastedCommit = 0;
    let gaugeWastedInventory = 0;
    for (let k = 0; k < UPDATES_PER_DECISION; k += 1) {
      this.nowMs += UPDATE_MS;
      // The browser's lifecycle checks the route state from the previous
      // 4 ms frame at the start of the next frame, so finish time has 4 ms
      // precision (not the decision boundary). Mirror that here.
      if (!this.finished && track.getRouteState(vehicle).lap > this.lapTarget) {
        this.finished = true;
        this.finishTimeMs = this.nowMs - this.raceStartMs;
        break;
      }
      const distanceBefore = track.getRouteState(vehicle).distance;
      const committedBefore = vehicle.runtime.committedGauge;
      const pendingBefore = vehicle.runtime.pendingGauge;
      vehicle.update(this.nowMs, this.input.snapshot(), track);
      const after = { x: vehicle.body.position.x, y: vehicle.body.position.y,
        z: vehicle.body.position.z };
      const route = track.runOuterRoutePass(vehicle, before, after,
        (tag) => vehicle.handleRouteSurfaceTag(tag));
      const projected = (after.x - before.x) * tangent.x + (after.y - before.y) * tangent.y +
        (after.z - before.z) * tangent.z;
      if (route.distance > distanceBefore + 1e-6) {
        this.stallProgress = 0;
        this.inGap = false;
      } else if (this.inGap) {
        gapProgress += projected;
      } else if (projected > 0) {
        this.stallProgress += projected;
        // Route gates are at most ~6.5 m apart: once the kart has covered
        // STALL_METRES without route progress the road is a gap, so count its
        // own displacement from here on (plus the metres already seen).
        if (this.stallProgress >= STALL_METRES) {
          gapProgress += this.stallProgress;
          this.stallProgress = 0;
          this.inGap = true;
        }
      }
      const pendingAfter = vehicle.runtime.pendingGauge;
      // Counters are capped at four slots per event: the native drift charge
      // reads the pre-collision velocity on the frame of a wall hit, which
      // can add hundreds of slots of pending charge that the cap discards.
      // Legitimate long drifts peak around three slots of pending.
      if (pendingAfter > pendingBefore) {
        gaugeGenerated += Math.min(4 * gaugeCap, pendingAfter - pendingBefore);
      } else if (pendingAfter < pendingBefore) {
        // Drift charge was committed (or partly lost in a collision): whatever
        // does not fit under the cap is discarded by the game.
        const overflow = Math.max(0, Math.min(4 * gaugeCap, pendingBefore) -
          Math.max(0, gaugeCap - committedBefore));
        gaugeWasted += overflow;
        gaugeWastedCommit += overflow;
      }
      before.x = after.x; before.y = after.y; before.z = after.z;
      vehicle.state.trackProgress = route.distance;
      // The browser's driving loop calls updateModeInventory every 4 ms frame,
      // right after the vehicle update and before the kart animation. Calling
      // it once per decision converts a full drift gauge to a nitro one
      // frame late, which changes the observation (gauge/nitro one-hot) and the
      // policy's next action.
      const nitroBeforeConvert = vehicle.state.nitro ?? 0;
      if (vehicle.updateModeInventory()) {
        converted = true;
        this.gaugeFullEvents += 1;
        // A full booster inventory cannot store the new nitro: it is lost.
        if ((vehicle.state.nitro ?? 0) === nitroBeforeConvert) {
          gaugeWasted += gaugeCap;
          gaugeWastedInventory += gaugeCap;
        }
      }
      // The browser publishes the kart animation state after each 4 ms game
      // frame; slot 2/4/5/6 switches the booster acceleration factor
      // (applyLongitudinalForce), so it is part of headless physics.
      advanceKartAnimation(vehicle, this.kartAnimation, this.nowMs);
      if (vehicle.runtime.collisionMotionHit) wallHit = true;
    }
    this.totalGaugeGenerated += gaugeGenerated;
    this.totalGaugeWasted += gaugeWasted;
    const instantNow = vehicle.runtime.instantAccelerationActive === true;
    if (instantNow && !this.instantWasActive) this.totalInstantUses += 1;
    this.instantWasActive = instantNow;
    const nitroAfter = vehicle.state.nitro ?? 0;
    const nitroGain = Math.max(0, nitroAfter - nitroBefore);

    const route = track.getRouteState(vehicle);
    const distance = route.distance;
    const raceDistance = Math.max(0, distance);
    const ds = distance - this.lastStepDistance;
    this.lastStepDistance = distance;

    // --- termination checks ---
    const bodyPosClient = vehicle.body.position;
    const centre = this.roadFrame(raceDistance, bodyPosClient);
    const delta = {
      x: bodyPosClient.x - centre.position.x,
      y: bodyPosClient.y - centre.position.y,
      z: bodyPosClient.z - centre.position.z,
    };
    const lateral = delta.x * centre.right.x + delta.y * centre.right.y + delta.z * centre.right.z;
    const height = delta.x * centre.up.x + delta.y * centre.up.y + delta.z * centre.up.z;
    const halfWidth = lateral >= 0 ? centre.rightWidth : centre.leftWidth;
    const offTrack = Math.abs(lateral) > halfWidth + 1.5 || height < -4;

    const finish = route.lap > this.lapTarget;
    if (finish && !this.finished) {
      this.finished = true;
      this.finishTimeMs = this.nowMs - this.raceStartMs;
    }

    if (!this.finished) {
      if (offTrack) {
        this.failed = true;
        this.failReason = "off-track";
      } else if (!vehicle.wheels.grounded) {
        if (this.airborneSinceMs < 0) this.airborneSinceMs = this.nowMs;
        else if (this.nowMs - this.airborneSinceMs > AIR_LIMIT_MS) {
          this.failed = true;
          this.failReason = "airborne";
        }
      } else {
        this.airborneSinceMs = -1;
      }
      if (raceDistance > this.bestDistance + 0.5) {
        this.bestDistance = raceDistance;
        this.lastProgressMs = this.nowMs;
      }
      if (!this.failed && this.nowMs - this.lastProgressMs > STALL_LIMIT_MS) {
        this.failed = true;
        this.failReason = "stalled";
      }
      if (!this.failed && this.nowMs - this.raceStartMs > RACE_TIME_LIMIT_MS) {
        this.failed = true;
        this.failReason = "timeout";
      }
    }

    // --- reward (metres; stage 2 zeroes the gauge term) ---
    // Progress along the track in route metres: the native route distance,
    // plus the road the route graph does not cover in the gaps, de-quantised
    // by a causal moving average.
    // Everything is expressed in route metres (real metres x lapLength /
    // realLapLength) so a finished race still totals the route length and the
    // tuned time cost c keeps its meaning.
    const rawProgress = REWARD_ROUTE ? ds : (ds + gapProgress) * this.progressScale;
    const windowSize = this.rewardWindowSize;
    let progressMetres;
    let pipeline = 0;
    if (windowSize <= 1) {
      progressMetres = rawProgress;
    } else {
      const cursor = this.steps % windowSize;
      this.progressWindowSum -= this.progressWindow[cursor];
      this.progressWindow[cursor] = rawProgress;
      this.progressWindowSum += rawProgress;
      this.progressWindowCount = Math.min(windowSize, this.progressWindowCount + 1);
      progressMetres = this.progressWindowSum / this.progressWindowCount;
      if (this.failed || this.finished) {
        // Flush what the window still owes: raw value of age a has been paid
        // (a + 1) / W so far.
        for (let a = 0; a < windowSize; a += 1) {
          const value = this.progressWindow[(cursor - a + windowSize) % windowSize];
          pipeline += value * (windowSize - 1 - a) / windowSize;
        }
      }
    }
    let reward = progressMetres + pipeline;
    let bonus = 0;
    if (this.rewardGaugeBonus !== false) {
      bonus += GAUGE_BONUS * Math.max(nitroGain, converted ? 1 : 0);
      if (MINI_BONUS > 0) {
        const psNow = vehicle.runtime.physicsState ?? 0;
        if (psNow === 2 && this.tele && this.tele.lastPs !== 2) bonus += MINI_BONUS;
      }
    }
    reward += bonus;
    // Stage 3 time cost: a constant reward per second. Since sum(ds) is the
    // fixed remaining distance for any finished episode, this makes the return
    // D - c*T, i.e. the policy is rewarded for finishing sooner.
    if (this.timeCostPerSecond) reward -= this.timeCostPerSecond * DT_SECONDS;
    // Collision penalty is opt-in (KART_WALL_PENALTY, reward metres per wall
    // tick). The record evaluation stays result-only; this is a training-time
    // shaping term for runs that want fewer wall contacts.
    let wallPenalty = 0;
    if (wallHit) {
      wallPenalty = WALL_PENALTY;
      this.totalWallTicks += 1;
    }
    reward -= wallPenalty;
    if (this.failed) reward -= 50;

    if (REWARD_TIMEGO) {
      // r = ds - c*dt (+ bonuses) at the top; Phi(s') - Phi(s) = -ds, and a
      // terminal state has Phi = 0, so the terminal step also loses the
      // distance that was still to go.
      const remaining = this.lapLength * this.lapTarget - distance;
      const terminal = this.failed || this.finished;
      reward = bonus - wallPenalty - this.timeCostPerSecond * DT_SECONDS
        - (terminal ? Math.min(Math.max(0, remaining), TIMEGO_FAIL_CAP)
          + (this.failed ? 50 : 0) : 0);
    }

    if (this.failed || this.finished) this.lastStepDistance = 0;
    this.steps += 1;
    const tele = this.tele;
    if (tele) {
      const runtime = vehicle.runtime;
      const ps = runtime.physicsState ?? 0;
      tele.stateSteps[ps] = (tele.stateSteps[ps] ?? 0) + 1;
      if (vehicle.state.drifting) tele.driftSteps += 1;
      if (runtime.instantAccelerationActive === true) tele.instantSteps += 1;
      if (wallHit) tele.wallSteps += 1;
      if (ps === 2 && tele.lastPs !== 2) tele.minis += 1;
      if (action[1] !== 0 && tele.lastThrottle === 0) tele.lifts += 1;
      if (action[2] === 1 && tele.lastDriftKey === 0) tele.driftStarts += 1;
      tele.lastPs = ps;
      tele.lastThrottle = action[1];
      tele.lastDriftKey = action[2];
      const sector = Math.floor(distance / TELEMETRY_SECTOR_M);
      if (sector >= 0 && sector < tele.sectorSteps.length) {
        const kmh = runtime.cachedDisplaySpeedKmh ?? 0;
        tele.sectorSteps[sector] += 1;
        const sectorState = tele.sectorState[sector] ?? (tele.sectorState[sector] = {});
        sectorState[ps] = (sectorState[ps] ?? 0) + 1;
        tele.sectorSpeedSum[sector] += kmh;
        if (kmh < tele.sectorMin[sector]) tele.sectorMin[sector] = kmh;
        if (wallHit) tele.sectorWalls[sector] += 1;
      }
    }
    this.obsBuilder.build({
      vehicle, previousAction: this.previousAction,
      startWindowRemainingMs: this.startWindowMs(), nowMs: this.nowMs,
    });
    this.buildStackedObs();

    return {
      obs: this.obs,
      reward,
      terminated: this.failed || this.finished,
      truncated: false,
      info: {
        ...this.info(),
        ds, progress: progressMetres, rawProgress,
        gapProgress: gapProgress * this.progressScale,
        lateral, height, offTrack, wallHit, nitroGain,
        gaugeConverted: converted, action,
        gaugeGenerated, gaugeWastedCommit, gaugeWastedInventory,
      },
    };
  }

  /**
   * Per-head bitmask of valid actions for the next decision (bit k of byte h
   * = action k of head h). Sampling, the PPO update, evaluation and
   * exploration all consume this one mask.
   *
   *  - nitro "on" only when the native startNormalBooster would accept it
   *    (first slot is a booster, physicsState 0/18);
   *  - instant "on" only when the exceed gauge is usable;
   *  - throttle lift / brake while a booster still has more than
   *    MASK_BOOST_MS left (forward-up cancels the running booster).
   */
  actionMask() {
    const runtime = this.vehicle.runtime;
    const tuning = this.vehicle.tuning;
    const state = runtime.physicsState;
    const nitroReady = runtime.speedSlots?.[0] === 6 && !runtime.speedSlotDisabled?.[0] &&
      (state === 0 || state === 18);
    const instantReady = (runtime.instantGauge ?? 0) >= (tuning.instAccelGaugeMinUsable ?? 0);
    let throttle = 0b111;
    if (MASK_BOOST && (state === 3 || state === 4 || state === 10) &&
        (runtime.stateRemainingMs ?? 0) > MASK_BOOST_MS) {
      throttle = 0b001;
    }
    return [
      0b1111,
      throttle,
      0b11,
      !MASK_NITRO || nitroReady ? 0b11 : 0b01,
      !MASK_INSTANT || instantReady ? 0b11 : 0b01,
    ];
  }

  info() {
    const vehicle = this.vehicle;
    const route = vehicle ? this.world.track.getRouteState(vehicle) : { lap: 0, distance: 0 };
    const gaugeCap = vehicle ? Math.max(1, vehicle.tuning.driftMaxGauge) : 1;
    return {
      episode: this.episode,
      steps: this.steps,
      nowMs: this.nowMs,
      raceDistance: Math.max(0, route.distance),
      lap: route.lap,
      lapTarget: this.lapTarget,
      speed: vehicle ? vehicle.displaySpeedKmh() : 0,
      finished: this.finished,
      failed: this.failed,
      failReason: this.failReason,
      finishTimeMs: this.finishTimeMs,
      wallTicks: this.totalWallTicks,
      gaugeFullEvents: this.gaugeFullEvents,
      instantUses: this.totalInstantUses,
      boostUses: vehicle ? (vehicle.runtime.resultBoosterCount ?? 0) : 0,
      gaugeGenerated: this.totalGaugeGenerated / gaugeCap,
      gaugeWasted: this.totalGaugeWasted / gaugeCap,
      spawn: this.spawn,
      previousAction: this.previousAction.slice(),
    };
  }

  /**
   * What happened in the episode that just ended: where it started, how it
   * ended, how the time split between physics states, and per 100 m sector
   * the time, speeds and wall hits. Logged by the worker for every training
   * and evaluation episode (KART_EPISODE_LOG).
   */
  episodeSummary() {
    const info = this.info();
    const tele = this.tele;
    const ms = (steps) => steps * DECISION_MS;
    const sectors = [];
    if (tele) {
      for (let i = 0; i < tele.sectorSteps.length; i += 1) {
        if (!tele.sectorSteps[i]) continue;
        sectors.push({
          s: i * TELEMETRY_SECTOR_M, ms: ms(tele.sectorSteps[i]),
          meanKmh: Math.round(tele.sectorSpeedSum[i] / tele.sectorSteps[i]),
          minKmh: Number.isFinite(tele.sectorMin[i]) ? Math.round(tele.sectorMin[i]) : null,
          walls: tele.sectorWalls[i],
          stateMs: Object.fromEntries(Object.entries(tele.sectorState[i] ?? {})
            .map(([k, v]) => [k, ms(v)])),
        });
      }
    }
    const spawn = this.spawn ?? {};
    const num = (value, digits) => Number.isFinite(Number(value)) ? +Number(value).toFixed(digits) : null;
    return {
      spawn: {
        kind: spawn.kind ?? null, s: Math.round(spawn.s ?? 0), lap: spawn.lap ?? 0,
        lane: num(spawn.lane, 2), speed: num(spawn.speed, 2), nitro: spawn.nitro ?? 0,
        gauge: num(spawn.gauge, 3), instant: num(spawn.instant, 3), slot: spawn.startSlot ?? null,
      },
      steps: info.steps, ms: ms(info.steps),
      finished: info.finished, finishMs: info.finished ? info.finishTimeMs : null,
      failed: info.failed, failReason: info.failReason || null,
      distance: Math.round(info.raceDistance),
      endS: Math.round(info.raceDistance - Math.max(0, info.lap - 1) * this.lapLength),
      lap: info.lap, wallTicks: info.wallTicks,
      boostUses: info.boostUses, instantUses: info.instantUses,
      gaugeGenerated: num(info.gaugeGenerated, 2), gaugeWasted: num(info.gaugeWasted, 2),
      stateMs: tele ? Object.fromEntries(Object.entries(tele.stateSteps).map(([k, v]) => [k, ms(v)])) : {},
      driftMs: tele ? ms(tele.driftSteps) : 0,
      instantMs: tele ? ms(tele.instantSteps) : 0,
      wallMs: tele ? ms(tele.wallSteps) : 0,
      minis: tele ? tele.minis : 0, lifts: tele ? tele.lifts : 0,
      driftStarts: tele ? tele.driftStarts : 0,
      sectors,
    };
  }
}

/** Reproduce one exact episode (used by .ksv export and replays). */
export function replayEpisode({ world, provider, seed, spawn, actions, onFrame, recordEveryMs = 100 }) {
  const env = new KartSimEnv({ world, provider, seed });
  env.rewardGaugeBonus = false;
  env.reset({ mode: 3, spawn, seed });
  const frames = [];
  let nextRecord = 0;
  const capture = () => {
    if (!onFrame) return;
    onFrame(env);
  };
  for (let i = 0; i < actions.length; i += 1) {
    if (env.finished || env.failed) break;
    const step = env.step(actions[i]);
    if (env.nowMs >= nextRecord) {
      nextRecord += recordEveryMs;
      capture();
      frames.push({ nowMs: env.nowMs });
    }
    if (step.terminated) break;
  }
  return { env, frames };
}
