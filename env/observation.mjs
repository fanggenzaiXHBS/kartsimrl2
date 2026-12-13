/**
 * Policy observation, 88 floats.
 *
 * All values are scaled into roughly [-3, 3] and sanitised (never NaN/Inf).
 * Layout (index: field):
 *   0 speed_kmh/300                 1 v_forward/80              2 v_right/80
 *   3 v_up/20                       4 yaw_rate/10               5 slip_sin
 *   6 slip_cos                      7 heading_sin               8 heading_cos
 *   9 lateral/8                    10 height/4                 11 lap_progress
 *  12 race_progress                13 lap/lap_target           14 gauge_ratio
 *  15 nitro/4                      16 boost_active (start/nitro/drift[/dual]) 17 boost_remaining/3
 *  18 drifting                     19 drift_direction          20 miniboost window/0.5[/active mini]
 *  21 instant_ratio                22 instant_active           23 charger_pending/5
 *  24 charger_active               25 start_window             26 remaining_to_finish (laps)
 *  27 final_lap                    28 grounded                 29 road_surface/4
 *  30..42 previous action one-hot (4+3+2+2+2)
 *  43..77 seven look-ahead points × (lateral, vertical, forward, leftWidth, rightWidth)
 *  78..84 seven wall rays / 45 m
 *  85..87 three 8 m-ahead road probes (left/centre/right) surface token / 4
 *
 * KART_OBS_DUAL=1 switches on an experimental variant (same 88-wide layout):
 * boost_active/boost_remaining also cover physicsState 10 (the dual phase),
 * and channel 20 covers the active mini boost (B44) as well as the B50 pre
 * window. Default off so older checkpoints still reproduce bit-exactly.
 */
import { SURFACE_NAMES, SURFACE_ROAD, SURFACE_OTHER, classifyRoadDescriptor } from "./provider.mjs";
import { encodePreviousAction, PREVIOUS_ACTION_DIM } from "./action.mjs";

export const OBS_DUAL_BOOST = process.env.KART_OBS_DUAL === "1";
// KART_OBS_HOLD=1: at the four route-compression gaps the route-distance
// sample jumps 50-80 m between two decisions. Hold the last good centreline
// frame, advance it with the kart, and extrapolate the look-ahead straight
// until the raw sample returns near the kart. Default off.
export const OBS_HOLD_GAP = process.env.KART_OBS_HOLD === "1";

// KART_OBS_EXTRA=1 appends four native run-state values the 88-wide layout
// cannot express (see the "观测盲点" notes): remaining dual-booster time
// (physicsState 10), remaining drift-exit mini boost (state 2), drift charge
// already above the gauge cap (the part a commit would discard), and whether
// the drift charge window is open. New columns start at zero weight in the
// first layer, so a checkpoint trained without them is unchanged at load.
export const OBS_EXTRA = process.env.KART_OBS_EXTRA === "1";
export const OBS_EXTRA_DIM = OBS_EXTRA ? 4 : 0;

// KART_OBS_TERRAIN=1 appends 18 terrain-probe values: for three look-ahead
// distances (20/50/100 m) and three lateral offsets (-24/0/+24 m), a downward
// ray finds the highest drivable surface. Each probe contributes the surface
// height relative to the main centreline at that point (divided by 5) and its
// road-surface token (/4). This lets the policy see elevated platforms and
// shortcut surfaces that the single-centreline look-ahead cannot express.
export const OBS_TERRAIN = process.env.KART_OBS_TERRAIN === "1";
export const TERRAIN_AHEAD = [20, 50, 100];
export const TERRAIN_OFFSETS = [-24, 0, 24];
export const OBS_TERRAIN_DIM = OBS_TERRAIN
  ? TERRAIN_AHEAD.length * TERRAIN_OFFSETS.length * 2 : 0;

export const LOOKAHEAD_DISTANCES = [4, 10, 20, 35, 55, 85, 120];
export const WALL_RAY_ANGLES = [-90, -60, -30, 0, 30, 60, 90];
export const WALL_RAY_MAX = 45;
export const ROAD_PROBE_DISTANCE = 8;
export const ROAD_PROBE_OFFSETS = [-4, 0, 4];
export const BASE_OBS_DIM = 30 + PREVIOUS_ACTION_DIM
  + LOOKAHEAD_DISTANCES.length * 5 + WALL_RAY_ANGLES.length + ROAD_PROBE_OFFSETS.length
  + OBS_EXTRA_DIM + OBS_TERRAIN_DIM;
// KART_OBS_STACK="0,8,32" stacks the base observation at the given decision
// lags into one wire frame (current frame first). Default: no stacking.
const STACK_SPEC = (process.env.KART_OBS_STACK ?? "").trim();
export const OBS_STACK_LAGS = STACK_SPEC
  ? STACK_SPEC.split(",").map((part) => Number.parseInt(part, 10))
  : [];
if (OBS_STACK_LAGS.some((lag) => !Number.isInteger(lag) || lag < 0)) {
  throw new Error(`KART_OBS_STACK lags must be non-negative integers: ${STACK_SPEC}`);
}
export const OBS_DIM = BASE_OBS_DIM * (OBS_STACK_LAGS.length || 1);

const f32 = Math.fround;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const finite = (v) => (Number.isFinite(v) ? v : 0);
const safeDiv = (a, b, fallback = 0) => (Math.abs(b) < 1e-6 ? fallback : clamp(a / b, -4, 4));
const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;

function unit(v) {
  const length = Math.hypot(v.x, v.y, v.z) || 1;
  return { x: v.x / length, y: v.y / length, z: v.z / length };
}

export class ObservationBuilder {
  constructor({ track, provider, lapTarget }) {
    this.track = track;
    this.provider = provider;
    this.lapTarget = lapTarget;
    this.values = new Float32Array(BASE_OBS_DIM);
    this.gap = null;
    this.prevCarPos = null;
    this.prevSamplePos = null;
    this.lastCentre = null;
  }

  /** Clear per-episode centreline history (route resets land elsewhere). */
  reset() {
    this.gap = null;
    this.prevCarPos = null;
    this.prevSamplePos = null;
    this.lastCentre = null;
  }

  /** @param {object} ctx */
  build(ctx) {
    const { vehicle, previousAction, startWindowRemainingMs = 0, nowMs = 0 } = ctx;
    const values = this.values;
    values.fill(0);
    const provider = this.provider;
    const lapTarget = this.lapTarget;
    const lapLength = provider.lapLength;
    const route = this.track.getRouteState(vehicle);
    const distance = route.distance;
    const raceDistance = Math.max(0, distance);
    const s = provider.wrap(raceDistance);
    const rawCentre = provider.sample(s);
    let centre = rawCentre;
    let gapActive = false;
    if (OBS_HOLD_GAP) {
      const carPos = vehicle.body.position;
      const carStep = this.prevCarPos
        ? Math.hypot(carPos.x - this.prevCarPos.x, carPos.y - this.prevCarPos.y,
          carPos.z - this.prevCarPos.z) : 0;
      const sampleStep = this.prevSamplePos
        ? Math.hypot(rawCentre.position.x - this.prevSamplePos.x,
          rawCentre.position.y - this.prevSamplePos.y,
          rawCentre.position.z - this.prevSamplePos.z) : 0;
      if (!this.gap && this.lastCentre && carStep > 0.05 && sampleStep > carStep + 3) {
        this.gap = {
          position: { ...this.lastCentre.position },
          forward: { ...this.lastCentre.forward },
          right: { ...this.lastCentre.right },
          up: { ...this.lastCentre.up },
          leftWidth: this.lastCentre.leftWidth,
          rightWidth: this.lastCentre.rightWidth,
          startS: s,
          startMs: nowMs,
        };
      }
      if (this.gap) {
        // Dead-reckon the held centreline with the kart so lateral stays the
        // kart's true offset from the last good centreline.
        this.gap.position.x += carPos.x - this.prevCarPos.x;
        this.gap.position.y += carPos.y - this.prevCarPos.y;
        this.gap.position.z += carPos.z - this.prevCarPos.z;
        const dSamp = Math.hypot(rawCentre.position.x - carPos.x,
          rawCentre.position.y - carPos.y, rawCentre.position.z - carPos.z);
        const ended = (dSamp < 12 && s - this.gap.startS > 0.5) || dSamp < 5 ||
          nowMs - this.gap.startMs > 2000;
        if (ended) {
          this.gap = null;
          this.lastCentre = rawCentre;
        } else {
          centre = this.gap;
          gapActive = true;
        }
      } else {
        this.lastCentre = rawCentre;
      }
      this.prevCarPos = { x: carPos.x, y: carPos.y, z: carPos.z };
      this.prevSamplePos = { ...rawCentre.position };
    }
    const body = vehicle.body;
    const runtime = vehicle.runtime;
    const state = vehicle.state;
    const wheels = vehicle.wheels;

    const bodyPosClient = body.position; // body.position is already in client coords
    const delta = {
      x: body.position.x - centre.position.x,
      y: body.position.y - centre.position.y,
      z: body.position.z - centre.position.z,
    };
    const lateral = dot(delta, centre.right);
    const height = dot(delta, centre.up);
    const headingCos = clamp(dot(centre.forward, body.forward), -1, 1);
    const headingSin = clamp(dot(centre.forward, body.right), -1, 1);
    const yawRate = dot(body.angularVelocity, body.up);

    const lapProgress = distance >= 0 ? s / lapLength : 0;
    const lap = Math.max(0, route.lap);
    const raceProgress = clamp((Math.max(0, distance) / (lapLength * lapTarget)), 0, 1);
    const remainingToFinish = Math.max(0, lapLength * lapTarget - Math.max(0, distance));

    let i = 0;
    values[i++] = clamp(vehicle.displaySpeedKmh() / 300, 0, 2);
    values[i++] = safeDiv(runtime.localForwardSpeed, 80);
    values[i++] = safeDiv(runtime.localRightSpeed, 80);
    values[i++] = safeDiv(runtime.localUpSpeed, 20);
    values[i++] = safeDiv(yawRate, 10);
    const slip = Math.atan2(runtime.localRightSpeed, runtime.localForwardSpeed);
    values[i++] = Math.sin(slip);
    values[i++] = Math.cos(slip);
    values[i++] = headingSin;
    values[i++] = headingCos;
    values[i++] = clamp(lateral / 8, -4, 4);
    values[i++] = clamp(height / 4, -4, 4);
    values[i++] = lapProgress;
    values[i++] = raceProgress;
    values[i++] = lapTarget > 0 ? lap / lapTarget : 0;
    values[i++] = clamp(vehicle.mainGaugeRatio?.() ?? 0, 0, 1.2);
    values[i++] = clamp((state.nitro ?? 0) / 4, 0, 1);
    // physicsState 1 is the start booster (startVehicleRaceBooster sets it);
    // 3/4 are normal and drift boosts. All share the remaining-time timer.
    // The KART_OBS_DUAL variant also exposes 10 (the dual phase of the same
    // nitro) so the policy can compare dual remaining with the mini window.
    const boosting = runtime.physicsState === 1 || runtime.physicsState === 3 ||
      runtime.physicsState === 4 || (OBS_DUAL_BOOST && runtime.physicsState === 10);
    values[i++] = boosting ? 1 : 0;
    values[i++] = boosting ? clamp(runtime.stateRemainingMs / 3000, 0, 1) : 0;
    values[i++] = state.drifting ? 1 : 0;
    values[i++] = state.drifting ? clamp(state.driftDirection ?? 0, -1, 1) : 0;
    const miniWindow = OBS_DUAL_BOOST
      ? Math.max(runtime.driftLifecycleB50 ?? 0, runtime.driftLifecycleB44 ?? 0)
      : (runtime.driftLifecycleB50 ?? 0);
    values[i++] = clamp(miniWindow / 0.5, 0, 1);
    const instantCapacity = Math.max(1, vehicle.tuning.instAccelGaugeLength ?? 1);
    const instantRatio = clamp(runtime.instantGauge / instantCapacity, 0, 1);
    values[i++] = instantRatio;
    values[i++] = runtime.instantAccelerationActive ? 1 : 0;
    values[i++] = clamp((runtime.chargerPendingUses ?? 0) / 5, 0, 1);
    values[i++] = runtime.chargerActive ? 1 : 0;
    values[i++] = startWindowRemainingMs > 0 ? clamp(startWindowRemainingMs / 1000, 0, 1) : 0;
    values[i++] = clamp(remainingToFinish / lapLength, 0, 2);
    values[i++] = lapTarget > 0 && lap >= lapTarget ? 1 : 0;
    values[i++] = wheels.grounded ? 1 : 0;
    values[i++] = wheels.roadDescriptor
      ? classifyRoadDescriptor(wheels.roadDescriptor) / 4 : SURFACE_OTHER / 4;

    i += encodePreviousAction(values.subarray(i), previousAction);

    // Look-ahead centreline geometry, in the vehicle body frame.
    const forwardNorm = unit(body.forward);
    const rightNorm = unit(body.right);
    const upNorm = unit(body.up);
    for (const ahead of LOOKAHEAD_DISTANCES) {
      const point = gapActive
        ? {
          position: {
            x: centre.position.x + centre.forward.x * ahead,
            y: centre.position.y + centre.forward.y * ahead,
            z: centre.position.z + centre.forward.z * ahead,
          },
          leftWidth: centre.leftWidth,
          rightWidth: centre.rightWidth,
        }
        : provider.sample(s + ahead);
      // Point relative to the kart: forward is positive, lateral is along
      // the kart's body.right (the native left-hand side vector).
      const delta = {
        x: point.position.x - bodyPosClient.x,
        y: point.position.y - bodyPosClient.y,
        z: point.position.z - bodyPosClient.z,
      };
      values[i++] = clamp(dot(delta, rightNorm) / 10, -4, 4);
      values[i++] = clamp(dot(delta, upNorm) / 5, -4, 4);
      values[i++] = clamp(dot(delta, forwardNorm) / 120, -1, 1);
      values[i++] = clamp(point.leftWidth / 30, 0, 1);
      values[i++] = clamp(point.rightWidth / 30, 0, 1);
    }

    // Wall rays fanned around the route tangent, measured from the kart.
    const horizontalForward = unit({
      x: centre.forward.x, y: 0, z: centre.forward.z,
    });
    const horizontalRight = unit({
      x: centre.right.x, y: 0, z: centre.right.z,
    });
    const rayOrigin = {
      x: bodyPosClient.x + centre.up.x * 0.6,
      y: bodyPosClient.y + centre.up.y * 0.6,
      z: bodyPosClient.z + centre.up.z * 0.6,
    };
    for (const angle of WALL_RAY_ANGLES) {
      const radians = (angle * Math.PI) / 180;
      const dir = unit({
        x: horizontalForward.x * Math.cos(radians) + horizontalRight.x * Math.sin(radians),
        y: 0,
        z: horizontalForward.z * Math.cos(radians) + horizontalRight.z * Math.sin(radians),
      });
      const hit = this.track.rayQuery(rayOrigin, {
        x: dir.x * WALL_RAY_MAX, y: dir.y * WALL_RAY_MAX, z: dir.z * WALL_RAY_MAX,
      }, true);
      let distanceToWall = WALL_RAY_MAX;
      if (hit?.point) {
        distanceToWall = clamp(Math.hypot(
          hit.point.x - rayOrigin.x, hit.point.y - rayOrigin.y, hit.point.z - rayOrigin.z),
          0, WALL_RAY_MAX);
      }
      values[i++] = clamp(distanceToWall / WALL_RAY_MAX, 0, 1);
    }

    for (const offset of ROAD_PROBE_OFFSETS) {
      if (gapActive) {
        const origin = {
          x: centre.position.x + centre.forward.x * ROAD_PROBE_DISTANCE +
            centre.right.x * offset + centre.up.x * 1.5,
          y: centre.position.y + centre.forward.y * ROAD_PROBE_DISTANCE +
            centre.right.y * offset + centre.up.y * 1.5,
          z: centre.position.z + centre.forward.z * ROAD_PROBE_DISTANCE +
            centre.right.z * offset + centre.up.z * 1.5,
        };
        const hit = this.track.rayQuery(origin, {
          x: -centre.up.x * 4, y: -centre.up.y * 4, z: -centre.up.z * 4,
        }, false);
        values[i++] = hit?.roadDescriptor
          ? classifyRoadDescriptor(hit.roadDescriptor) / 4 : SURFACE_OTHER / 4;
      } else {
        values[i++] = provider.roadAt(s + ROAD_PROBE_DISTANCE, offset) / 4;
      }
    }

    if (OBS_EXTRA) {
      const physicsState = runtime.physicsState;
      const gaugeCap = Math.max(1, vehicle.tuning.driftMaxGauge ?? 1);
      values[i++] = physicsState === 10
        ? clamp((runtime.stateRemainingMs ?? 0) / 3000, 0, 1) : 0;
      values[i++] = physicsState === 2
        ? clamp((runtime.driftLifecycleB44 ?? 0) / 0.5, 0, 1) : 0;
      values[i++] = clamp(Math.max(0,
        (runtime.committedGauge ?? 0) + (runtime.pendingGauge ?? 0) - gaugeCap) / gaugeCap, 0, 3);
      values[i++] = runtime.driftGaugeWindow ? 1 : 0;
    }

    if (OBS_TERRAIN) {
      for (const ahead of TERRAIN_AHEAD) {
        const point = provider.sample(s + ahead);
        for (const offset of TERRAIN_OFFSETS) {
          const origin = {
            x: point.position.x + point.right.x * offset + point.up.x * 20,
            y: point.position.y + point.right.y * offset + point.up.y * 20,
            z: point.position.z + point.right.z * offset + point.up.z * 20,
          };
          const hit = this.track.rayQuery(origin, {
            x: -point.up.x * 40, y: -point.up.y * 40, z: -point.up.z * 40,
          }, false);
          if (hit?.point) {
            const relative = (hit.point.x - point.position.x) * point.up.x
              + (hit.point.y - point.position.y) * point.up.y
              + (hit.point.z - point.position.z) * point.up.z;
            values[i++] = clamp(relative / 5, -4, 4);
            values[i++] = clamp((classifyRoadDescriptor(hit.roadDescriptor) ?? SURFACE_OTHER) / 4, 0, 1.25);
          } else {
            values[i++] = 0;
            values[i++] = 0;
          }
        }
      }
    }

    // Sanitise once: a single NaN would poison the whole batch.
    for (let k = 0; k < BASE_OBS_DIM; k += 1) values[k] = f32(finite(values[k]));
    return values;
  }
}

export { SURFACE_NAMES, SURFACE_ROAD };
