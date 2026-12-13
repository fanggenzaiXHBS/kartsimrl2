(() => {
  if (window.__kartPolicyRun) window.__kartPolicyRun.active = false;
  if (window.__modelRun) window.__modelRun.finished = true;
  // Bit-identical Math.exp/Math.atan2 across Node and Chrome. build.mjs
  // inlines env/deterministic-math.mjs here; V8's built-ins differ in the last
  // bit, which is enough to change the race line from the first boost.
  __DETERMINISTIC_MATH__
  const app = window.__kartRenderQaApp;
  if (!app) return "no-app";
  const POLICY = __POLICY__;
  const PROVIDER = __PROVIDER__;
  const W = POLICY.actor;
  const RMS = POLICY.rms;
  const DT = __DECISION_MS__;
  const ACT = { left: 0, right: 1, forward: 2, reverse: 3, drift: 4, nitro: 5, instant: 8 };
  const ALL = [0, 1, 2, 3, 4, 5, 8];
  const NEUTRAL = [0, 1, 0, 0, 0];
  const ACTION_DIMS = [4, 3, 2, 2, 2];
  const SURFACE_DIRT = 1, SURFACE_SLIP = 2, SURFACE_RAIL = 3, SURFACE_OTHER = 4;
  const LOOKAHEAD_DISTANCES = [4, 10, 20, 35, 55, 85, 120];
  const WALL_RAY_ANGLES = [-90, -60, -30, 0, 30, 60, 90];
  const WALL_RAY_MAX = 45;
  const ROAD_PROBE_DISTANCE = 8;
  const ROAD_PROBE_OFFSETS = [-4, 0, 4];
  const TERRAIN_AHEAD = [20, 50, 100];
  const TERRAIN_OFFSETS = [-24, 0, 24];
  const BASE_OBS_DIM = 30 + 13 + LOOKAHEAD_DISTANCES.length * 5 + WALL_RAY_ANGLES.length + ROAD_PROBE_OFFSETS.length;
  // Terrain checkpoints append 18 probe columns (see env/observation.mjs).
  // Take the dimension from the exported RMS so one template serves both.
  const OBS_DIM = POLICY.rms.mean.length;
  const USE_TERRAIN = OBS_DIM === BASE_OBS_DIM + TERRAIN_AHEAD.length * TERRAIN_OFFSETS.length * 2;
  const LAP_TARGET = __LAP_TARGET__;
  const f32 = Math.fround;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const finite = (v) => (Number.isFinite(v) ? v : 0);
  const safeDiv = (a, b, fallback = 0) => (Math.abs(b) < 1e-6 ? fallback : clamp(a / b, -4, 4));
  const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  function unit(v) {
    const length = Math.hypot(v.x, v.y, v.z) || 1;
    return { x: v.x / length, y: v.y / length, z: v.z / length };
  }
  function classifyRoadDescriptor(descriptor) {
    if (!descriptor || !descriptor.road) return SURFACE_OTHER;
    const attributes = descriptor.road.attributes ?? [];
    const surface = attributes.find((attribute) => attribute.name === "surface")?.value;
    if (surface === "dirt") return SURFACE_DIRT;
    if (surface === "slip") return SURFACE_SLIP;
    if (attributes.some((attribute) => attribute.name === "rail" && attribute.value)) return SURFACE_RAIL;
    return 0;
  }
  function encodePreviousAction(values, action) {
    const a = action.map((v, i) => Math.min(ACTION_DIMS[i] - 1, Math.max(0, Math.trunc(Number(v) || 0))));
    let cursor = 0;
    for (let i = 0; i < ACTION_DIMS.length; i += 1) {
      for (let k = 0; k < ACTION_DIMS[i]; k += 1) {
        values[cursor] = a[i] === k ? 1 : 0;
        cursor += 1;
      }
    }
    return cursor;
  }
  const ARR = PROVIDER.arrays;
  const N = PROVIDER.count;
  const UNIFORM = PROVIDER.uniform;
  const LAP_LENGTH = PROVIDER.lapLength;
  const wrap = (s) => ((s % LAP_LENGTH) + LAP_LENGTH) % LAP_LENGTH;
  function providerSample(s) {
    const wrapped = wrap(s);
    const pos = wrapped / UNIFORM;
    const i = Math.floor(pos) % N;
    const j = (i + 1) % N;
    const t = pos - Math.floor(pos);
    const lerp = (array, stride, k) => array[i * stride + k] + (array[j * stride + k] - array[i * stride + k]) * t;
    return {
      s: wrapped,
      position: { x: lerp(ARR.position, 3, 0), y: lerp(ARR.position, 3, 1), z: lerp(ARR.position, 3, 2) },
      forward: unit({ x: lerp(ARR.forward, 3, 0), y: lerp(ARR.forward, 3, 1), z: lerp(ARR.forward, 3, 2) }),
      up: unit({ x: lerp(ARR.up, 3, 0), y: lerp(ARR.up, 3, 1), z: lerp(ARR.up, 3, 2) }),
      right: unit({ x: lerp(ARR.right, 3, 0), y: lerp(ARR.right, 3, 1), z: lerp(ARR.right, 3, 2) }),
      leftWidth: lerp(ARR.leftWidth, 1, 0),
      rightWidth: lerp(ARR.rightWidth, 1, 0),
      surface: ARR.surface[i],
      slope: lerp(ARR.slope, 1, 0),
      curvature: lerp(ARR.curvature, 1, 0),
    };
  }
  const provider = {
    lapLength: LAP_LENGTH,
    step: PROVIDER.step,
    count: N,
    sample: providerSample,
    wrap,
    roadAt(s, lateralOffset = 0, drop = 4) {
      const c = providerSample(s);
      const origin = {
        x: c.position.x + c.right.x * lateralOffset + c.up.x * 1.5,
        y: c.position.y + c.right.y * lateralOffset + c.up.y * 1.5,
        z: c.position.z + c.right.z * lateralOffset + c.up.z * 1.5,
      };
      const hit = track.rayQuery(origin, { x: -c.up.x * drop, y: -c.up.y * drop, z: -c.up.z * drop }, false);
      if (!hit?.roadDescriptor) return SURFACE_OTHER;
      return classifyRoadDescriptor(hit.roadDescriptor);
    },
  };
  let track = null;
  function observation(vehicle, previousAction, startWindowRemainingMs, nowMs) {
    const values = new Float32Array(OBS_DIM);
    const lapTarget = LAP_TARGET;
    const route = track.getRouteState(vehicle);
    const distance = route.distance;
    const raceDistance = Math.max(0, distance);
    const s = wrap(raceDistance);
    const centre = providerSample(s);
    const body = vehicle.body;
    const runtime = vehicle.runtime;
    const state = vehicle.state;
    const wheels = vehicle.wheels;
    const delta = { x: body.position.x - centre.position.x, y: body.position.y - centre.position.y, z: body.position.z - centre.position.z };
    const lateral = dot(delta, centre.right);
    const height = dot(delta, centre.up);
    const headingCos = clamp(dot(centre.forward, body.forward), -1, 1);
    const headingSin = clamp(dot(centre.forward, body.right), -1, 1);
    const yawRate = dot(body.angularVelocity, body.up);
    const lapProgress = distance >= 0 ? s / LAP_LENGTH : 0;
    const lap = Math.max(0, route.lap);
    const raceProgress = clamp(raceDistance / (LAP_LENGTH * lapTarget), 0, 1);
    const remainingToFinish = Math.max(0, LAP_LENGTH * lapTarget - raceDistance);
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
    const boosting = runtime.physicsState === 1 || runtime.physicsState === 3 ||
      runtime.physicsState === 4;
    values[i++] = boosting ? 1 : 0;
    values[i++] = boosting ? clamp(runtime.stateRemainingMs / 3000, 0, 1) : 0;
    values[i++] = state.drifting ? 1 : 0;
    values[i++] = state.drifting ? clamp(state.driftDirection ?? 0, -1, 1) : 0;
    values[i++] = clamp((runtime.driftLifecycleB50 ?? 0) / 0.5, 0, 1);
    const instantCapacity = Math.max(1, vehicle.tuning.instAccelGaugeLength ?? 1);
    values[i++] = clamp(runtime.instantGauge / instantCapacity, 0, 1);
    values[i++] = runtime.instantAccelerationActive ? 1 : 0;
    values[i++] = clamp((runtime.chargerPendingUses ?? 0) / 5, 0, 1);
    values[i++] = runtime.chargerActive ? 1 : 0;
    values[i++] = startWindowRemainingMs > 0 ? clamp(startWindowRemainingMs / 1000, 0, 1) : 0;
    values[i++] = clamp(remainingToFinish / LAP_LENGTH, 0, 2);
    values[i++] = lap >= lapTarget ? 1 : 0;
    values[i++] = wheels.grounded ? 1 : 0;
    values[i++] = wheels.roadDescriptor ? classifyRoadDescriptor(wheels.roadDescriptor) / 4 : SURFACE_OTHER / 4;
    i += encodePreviousAction(values.subarray(i), previousAction);
    const forwardNorm = unit(body.forward);
    const rightNorm = unit(body.right);
    const upNorm = unit(body.up);
    for (const ahead of LOOKAHEAD_DISTANCES) {
      const point = providerSample(s + ahead);
      const d = { x: point.position.x - body.position.x, y: point.position.y - body.position.y, z: point.position.z - body.position.z };
      values[i++] = clamp(dot(d, rightNorm) / 10, -4, 4);
      values[i++] = clamp(dot(d, upNorm) / 5, -4, 4);
      values[i++] = clamp(dot(d, forwardNorm) / 120, -1, 1);
      values[i++] = clamp(point.leftWidth / 30, 0, 1);
      values[i++] = clamp(point.rightWidth / 30, 0, 1);
    }
    const horizontalForward = unit({ x: centre.forward.x, y: 0, z: centre.forward.z });
    const horizontalRight = unit({ x: centre.right.x, y: 0, z: centre.right.z });
    const rayOrigin = { x: body.position.x + centre.up.x * 0.6, y: body.position.y + centre.up.y * 0.6, z: body.position.z + centre.up.z * 0.6 };
    for (const angle of WALL_RAY_ANGLES) {
      const radians = (angle * Math.PI) / 180;
      const dir = unit({
        x: horizontalForward.x * Math.cos(radians) + horizontalRight.x * Math.sin(radians),
        y: 0,
        z: horizontalForward.z * Math.cos(radians) + horizontalRight.z * Math.sin(radians),
      });
      const hit = track.rayQuery(rayOrigin, { x: dir.x * WALL_RAY_MAX, y: dir.y * WALL_RAY_MAX, z: dir.z * WALL_RAY_MAX }, true);
      let distanceToWall = WALL_RAY_MAX;
      if (hit?.point) {
        distanceToWall = clamp(Math.hypot(hit.point.x - rayOrigin.x, hit.point.y - rayOrigin.y, hit.point.z - rayOrigin.z), 0, WALL_RAY_MAX);
      }
      values[i++] = clamp(distanceToWall / WALL_RAY_MAX, 0, 1);
    }
    for (const offset of ROAD_PROBE_OFFSETS) values[i++] = provider.roadAt(s + ROAD_PROBE_DISTANCE, offset) / 4;
    if (USE_TERRAIN) {
      for (const ahead of TERRAIN_AHEAD) {
        const point = providerSample(s + ahead);
        for (const offset of TERRAIN_OFFSETS) {
          const origin = {
            x: point.position.x + point.right.x * offset + point.up.x * 20,
            y: point.position.y + point.right.y * offset + point.up.y * 20,
            z: point.position.z + point.right.z * offset + point.up.z * 20,
          };
          const hit = track.rayQuery(origin, { x: -point.up.x * 40, y: -point.up.y * 40, z: -point.up.z * 40 }, false);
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
    for (let k = 0; k < OBS_DIM; k += 1) values[k] = f32(finite(values[k]));
    return values;
  }
  const NORM_MEAN = RMS.mean, NORM_VAR = RMS.var;
  // Float32 deterministic actor: the checkpoint weights are float32 and the
  // PyTorch actor runs in float32. Round every multiply/add (the product of two
  // float32 values is exact in float64, so f32(sum + product) emulates an FMA
  // into a float32 accumulator). This is not a bitwise clone of MKL, but it
  // matches the PyTorch argmax on the 3268-step browser trajectory.
  const linear = (x, w, b) => {
    const out = new Float32Array(b.length);
    for (let o = 0; o < b.length; o += 1) {
      const row = w[o];
      let sum = f32(b[o]);
      for (let i = 0; i < x.length; i += 1) sum = f32(sum + row[i] * x[i]);
      out[o] = sum;
    }
    return out;
  };
  const layerNorm = (x, gamma, beta) => {
    let mean = 0;
    for (let i = 0; i < x.length; i += 1) mean = f32(mean + x[i]);
    mean = f32(mean / x.length);
    let variance = 0;
    for (let i = 0; i < x.length; i += 1) {
      const d = f32(x[i] - mean);
      variance = f32(variance + f32(d * d));
    }
    variance = f32(variance / x.length);
    const inv = f32(1 / Math.sqrt(f32(variance + 1e-5)));
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i += 1) {
      out[i] = f32(f32(f32(f32(x[i] - mean) * inv) * gamma[i]) + beta[i]);
    }
    return out;
  };
  const silu = (x) => {
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i += 1) {
      const s = f32(1 / (1 + Math.exp(-x[i])));
      out[i] = f32(x[i] * s);
    }
    return out;
  };
  function normalize(obs) {
    const out = new Float32Array(obs.length);
    for (let i = 0; i < obs.length; i += 1) {
      let v = (obs[i] - NORM_MEAN[i]) / Math.sqrt(NORM_VAR[i] + 1e-4);
      out[i] = v > 5 ? 5 : v < -5 ? -5 : v;
    }
    return out;
  }
  function act(obs) {
    let x = normalize(obs);
    x = linear(x, W["trunk.0.weight"], W["trunk.0.bias"]);
    x = layerNorm(x, W["trunk.1.weight"], W["trunk.1.bias"]);
    x = silu(x);
    x = linear(x, W["trunk.3.weight"], W["trunk.3.bias"]);
    x = layerNorm(x, W["trunk.4.weight"], W["trunk.4.bias"]);
    x = silu(x);
    x = linear(x, W["trunk.6.weight"], W["trunk.6.bias"]);
    const action = [];
    for (let h = 0; h < 5; h += 1) {
      const logits = linear(x, W[`heads.${h}.weight`], W[`heads.${h}.bias`]);
      let best = 0;
      for (let k = 1; k < logits.length; k += 1) if (logits[k] > logits[best]) best = k;
      action.push(best);
    }
    return action;
  }
  const state = { prev: NEUTRAL.slice(), lastTick: -1, log: [], errors: [], active: true, ticks: 0 };
  window.__kartPolicyRun = state;
  const set = (a, down) => { try { app.input.setTouchAction(a, down); } catch (e) { state.errors.push(String(e)); } };
  const releaseAll = () => { for (const a of ALL) set(a, false); };
  const desired = (row) => ({
    left: row[0] === 1 || row[0] === 3,
    right: row[0] === 2 || row[0] === 3,
    forward: row[1] === 0,
    reverse: row[1] === 2,
    drift: row[2] === 1,
  });
  const apply = (row) => {
    const want = desired(row);
    const held = desired(state.prev);
    if (held.drift && !want.drift) set(ACT.drift, false);
    if (held.forward && !want.forward) set(ACT.forward, false);
    if (held.reverse && !want.reverse) set(ACT.reverse, false);
    if (held.left && !want.left) set(ACT.left, false);
    if (held.right && !want.right) set(ACT.right, false);
    if (!held.forward && want.forward) set(ACT.forward, true);
    if (!held.reverse && want.reverse) set(ACT.reverse, true);
    if (!held.left && want.left) set(ACT.left, true);
    if (!held.right && want.right) set(ACT.right, true);
    if (!held.drift && want.drift) set(ACT.drift, true);
    if (row[3] === 1 && state.prev[3] === 0) { set(ACT.nitro, true); set(ACT.nitro, false); }
    if (row[4] === 1 && state.prev[4] === 0) { set(ACT.instant, true); set(ACT.instant, false); }
    state.prev = row.slice();
  };
  // The deterministic driver owns the clock: it calls decide() exactly once
  // per decision interval, after the previous DT/4 fixed 4 ms physics
  // updates. There is intentionally no timer or rAF loop in this template.
  function decide(vehicle, elapsedMs, rawNowMs) {
    if (!state.active) return null;
    track = (app.session && app.session.track) || track;
    if (!vehicle || !track) return null;
    try { track.getRouteState(vehicle); } catch (e) {
      try { track.resetRouteState(vehicle, vehicle.body.position); } catch (e2) {
        state.errors.push(String(e2));
        return null;
      }
    }
    const elapsed = Math.max(0, Math.min(600000, Math.floor(elapsedMs)));
    const obs = observation(vehicle, state.prev, Math.max(0, 1200 - elapsed), rawNowMs);
    const action = act(obs);
    apply(action);
    state.ticks += 1;
    if ((state.ticks & 127) === 0) {
      state.log.push({
        ticks: state.ticks,
        elapsed,
        action: action.slice(),
        speed: vehicle.displaySpeedKmh(),
      });
    }
    return action;
  }
  window.__kartPolicy = {
    state,
    decide,
    observation,
    act,
    apply,
    releaseAll,
    DT,
    NEUTRAL,
    setTrack: (value) => { track = value; },
  };
  const firstVehicle = app.session && app.session.physics;
  return JSON.stringify({
    mode: "deterministic",
    obsDim: OBS_DIM,
    providerCount: N,
    lapLength: LAP_LENGTH,
    actorKeys: Object.keys(W).length,
    firstAction: firstVehicle ? act(observation(firstVehicle, NEUTRAL, 1200, performance.now())) : null,
  });
})()
