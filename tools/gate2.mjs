/**
 * Gate 2: every action head must have a real physical effect at the configured
 * decision interval (KART_DECISION_MS, default 32 ms).
 * All checks run on the untouched native physics.
 */
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv, DECISION_MS } from "../env/env.mjs";

const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
// Test durations are physical milliseconds; convert to decision ticks so the
// same effect is exercised at 16 ms and 32 ms. One-tick edge presses stay at 1.
const ticks = (ms) => Math.max(1, Math.round(ms / DECISION_MS));
const results = [];
const push = (name, ok, detail) => {
  results.push({ name, ok, ...detail });
  console.log(JSON.stringify({ name, ok, ...detail }));
};

function makeEnv(spawn) {
  const env = new KartSimEnv({ world, provider, seed: 21 });
  env.rewardGaugeBonus = false;
  env.reset({ mode: 3, spawn: { kind: "mid", lane: 0, startWindow: false,
    instant: 0, gauge: 0, lap: 1, ...spawn } });
  return env;
}
function step(env, action, ticks = 1) {
  let result;
  for (let i = 0; i < ticks; i += 1) result = env.step(action);
  return result;
}
const speedOf = (env) => env.vehicle.displaySpeedKmh();
const stateOf = (env) => ({
  speed: speedOf(env), state: env.vehicle.runtime.physicsState,
  nitro: env.vehicle.state.nitro, drifting: env.vehicle.state.drifting,
  driftDir: env.vehicle.state.driftDirection,
  b50: env.vehicle.runtime.driftLifecycleB50,
  instant: env.vehicle.runtime.instantAccelerationActive,
  yaw: env.vehicle.body.angularVelocity.y,
});

// ---------------------------------------------------------------- steering
{
  const baseline = makeEnv({ s: 60, speed: 30 });
  step(baseline, [0, 0, 0, 0, 0], ticks(640));
  const baseSpeed = speedOf(baseline);
  const baseYaw = baseline.vehicle.body.angularVelocity.y;

  const left = makeEnv({ s: 60, speed: 30 });
  step(left, [1, 0, 0, 0, 0], ticks(640));
  const leftYaw = left.vehicle.body.angularVelocity.y;

  const right = makeEnv({ s: 60, speed: 30 });
  step(right, [2, 0, 0, 0, 0], ticks(640));
  const rightYaw = right.vehicle.body.angularVelocity.y;

  const both = makeEnv({ s: 60, speed: 30 });
  step(both, [3, 0, 0, 0, 0], ticks(640));
  const bothYaw = both.vehicle.body.angularVelocity.y;
  const input = both.input.snapshot();
  const heldBoth = input.rawSteer === -1 && both.input.leftHeld && both.input.rightHeld;

  // The special both-press transition: release the right key while the left
  // stays held; rawSteer must flip without a chord release.
  step(both, [1, 0, 0, 0, 0], 1);
  const flip = both.input.snapshot().rawSteer === 1;

  push("steer_left_right_both", Math.sign(leftYaw) !== Math.sign(rightYaw) &&
    Math.sign(leftYaw) !== 0 && Math.abs(bothYaw) > Math.abs(baseYaw) * 3 && heldBoth && flip, {
    baseYaw, leftYaw, rightYaw, bothYaw, heldBoth, releaseToLeftFlipsRawSteer: flip,
    baseSpeed,
  });
}

// ------------------------------------------------------------------- brake
{
  const coast = makeEnv({ s: 60, speed: 45 });
  step(coast, [0, 1, 0, 0, 0], ticks(1000));
  const coastSpeed = speedOf(coast);
  const brake = makeEnv({ s: 60, speed: 45 });
  step(brake, [0, 2, 0, 0, 0], ticks(1000));
  const brakeSpeed = speedOf(brake);
  push("brake", brakeSpeed < coastSpeed - 8, {
    cruiseSpeed: +coastSpeed.toFixed(1), brakeSpeed: +brakeSpeed.toFixed(1),
    decelerationGap: +(coastSpeed - brakeSpeed).toFixed(1),
  });
}

// ------------------------------------------------- drift-exit mini booster
{
  // A drift that reaches a real slip state opens the 0.5 s mini-boost window
  // when it ends; forward-up then forward-down inside that window triggers the
  // native drift-exit boost (physics state 2).
  const env = makeEnv({ s: 60, speed: 35 });
  step(env, [0, 0, 0, 0, 0], ticks(320));
  step(env, [1, 0, 1, 0, 0], ticks(800)); // left + drift, build lateral slip
  const drifting = env.vehicle.state.drifting;
  step(env, [1, 0, 0, 0, 0], 1); // release drift
  let window = 0;
  for (let i = 0; i < ticks(640) && window <= 0; i += 1) {
    step(env, [1, 0, 0, 0, 0], 1);
    window = env.vehicle.runtime.driftLifecycleB50;
  }
  step(env, [1, 1, 0, 0, 0], 1); // forward-up cancels boost state
  const speedBefore = speedOf(env);
  step(env, [1, 0, 0, 0, 0], ticks(96)); // forward-down inside the window
  const state = env.vehicle.runtime.physicsState;
  const speedAfter = speedOf(env);
  push("release_throttle_mini_boost", drifting && window > 0 && state === 2 && speedAfter > speedBefore, {
    drifting, b50WindowSec: +window.toFixed(3), physicsState: state,
    speedBefore: +speedBefore.toFixed(1), speedAfter: +speedAfter.toFixed(1),
  });
}

// ----------------------------- continuous drift mini-boost (two cycles)
{
  // The native 0.5 s b50 window is one-shot per drift: a second forward-down
  // in the same window does not retrigger. Consecutive mini-boosts therefore
  // require two drift-exit cycles. This checks that the drift-exit boost can
  // be chained (连喷) and that the native dual booster (state 10) is covered
  // separately by nitro_plus_instant_stack.
  const env = makeEnv({ s: 60, speed: 35 });
  step(env, [0, 0, 0, 0, 0], ticks(320));
  const cycle = () => {
    step(env, [1, 0, 1, 0, 0], ticks(800)); // left + drift, build lateral slip
    const drifting = env.vehicle.state.drifting;
    step(env, [1, 0, 0, 0, 0], 1); // release drift
    let window = 0;
    for (let i = 0; i < ticks(640) && window <= 0; i += 1) {
      step(env, [1, 0, 0, 0, 0], 1);
      window = env.vehicle.runtime.driftLifecycleB50;
    }
    step(env, [1, 1, 0, 0, 0], 1); // forward-up
    const before = speedOf(env);
    step(env, [1, 0, 0, 0, 0], ticks(96)); // forward-down inside the window
    return {
      drifting, window, state: env.vehicle.runtime.physicsState,
      before, after: speedOf(env),
    };
  };
  const first = cycle();
  const second = cycle();
  const ok = first.drifting && first.window > 0 && first.state === 2 &&
    first.after > first.before &&
    second.drifting && second.window > 0 && second.state === 2 &&
    second.after > second.before;
  push("continuous_drift_mini_boost", ok, {
    first: { drifting: first.drifting, b50WindowSec: +first.window.toFixed(3),
      physicsState: first.state, speedBefore: +first.before.toFixed(1),
      speedAfter: +first.after.toFixed(1) },
    second: { drifting: second.drifting, b50WindowSec: +second.window.toFixed(3),
      physicsState: second.state, speedBefore: +second.before.toFixed(1),
      speedAfter: +second.after.toFixed(1) },
  });
}

// -------------------------------------------------------------- normal nitro
{
  const env = makeEnv({ s: 60, speed: 30, nitro: 2 });
  step(env, [0, 0, 0, 0, 0], ticks(160));
  const before = speedOf(env);
  const beforeNitro = env.vehicle.state.nitro;
  step(env, [0, 0, 0, 1, 0], 1); // rising edge: press booster
  const activated = env.vehicle.runtime.physicsState === 3;
  step(env, [0, 0, 0, 0, 0], ticks(160));
  const after = speedOf(env);
  const afterNitro = env.vehicle.state.nitro;
  push("nitro_booster", activated && afterNitro === beforeNitro - 1 && after > before, {
    activated, nitroBefore: beforeNitro, nitroAfter: afterNitro,
    speedBefore: +before.toFixed(1), speedAfter: +after.toFixed(1),
  });
}

// ---------------------------------------------------- instant (EX) gauge
{
  const env = makeEnv({ s: 60, speed: 30, instant: 1.0 });
  step(env, [0, 0, 0, 0, 0], ticks(160));
  const before = speedOf(env);
  step(env, [0, 0, 0, 0, 1], 1); // rising edge: GaugeState
  const active = env.vehicle.runtime.instantAccelerationActive;
  step(env, [0, 0, 0, 0, 0], ticks(320));
  const after = speedOf(env);
  const control = makeEnv({ s: 60, speed: 30, instant: 1.0 });
  step(control, [0, 0, 0, 0, 0], ticks(160) + 1 + ticks(320));
  const controlSpeed = speedOf(control);
  push("instant_acceleration", active && after > controlSpeed + 1, {
    active, speedBefore: +before.toFixed(1), speedAfter: +after.toFixed(1),
    controlSpeed: +controlSpeed.toFixed(1),
  });
}

// ------------------------------------ nitro then instant (double stacking)
{
  const env = makeEnv({ s: 60, speed: 30, nitro: 2, instant: 1.0 });
  step(env, [0, 0, 0, 0, 0], ticks(160));
  step(env, [0, 0, 0, 1, 0], ticks(1000)); // nitro for ~1 s
  const boostState = env.vehicle.runtime.physicsState;
  const beforeStack = speedOf(env);
  step(env, [0, 0, 0, 0, 1], 1); // instant on top
  const stacked = env.vehicle.runtime.instantAccelerationActive &&
    [3, 4, 10].includes(env.vehicle.runtime.physicsState);
  step(env, [0, 0, 0, 0, 0], ticks(320));
  const afterStack = speedOf(env);
  const control = makeEnv({ s: 60, speed: 30, nitro: 2, instant: 1.0 });
  step(control, [0, 0, 0, 0, 0], ticks(160));
  step(control, [0, 0, 0, 1, 0], ticks(1000));
  step(control, [0, 0, 0, 0, 0], 1 + ticks(320));
  const controlSpeed = speedOf(control);
  push("nitro_plus_instant_stack", [3, 4, 10].includes(boostState) && stacked && afterStack > controlSpeed + 1, {
    boosterState: boostState, stacked, speedBefore: +beforeStack.toFixed(1),
    speedAfter: +afterStack.toFixed(1), nitroOnlySpeed: +controlSpeed.toFixed(1),
  });
}

// --------------------------------------------------------------- start boost
{
  const env = new KartSimEnv({ world, provider, seed: 22 });
  env.rewardGaugeBonus = false;
  env.reset({ mode: 1 });
  step(env, [0, 0, 0, 0, 0], 1); // forward-down inside the GO window
  const state = env.vehicle.runtime.physicsState;
  step(env, [0, 0, 0, 0, 0], ticks(320));
  const speed = speedOf(env);
  push("start_booster", state === 3 || state === 4 || state === 2 || speed > 60, {
    physicsState: state, speedAfter10Ticks: +speed.toFixed(1),
  });
}

const failed = results.filter((row) => !row.ok);
const report = { passed: results.length - failed.length, total: results.length,
  failed: failed.map((row) => row.name), results, at: new Date().toISOString() };
const { mkdirSync, writeFileSync } = await import("node:fs");
mkdirSync("runs", { recursive: true });
writeFileSync("runs/gate2.json", JSON.stringify(report, null, 1));
console.log(JSON.stringify({ summary: report }, null, 1));
process.exit(failed.length ? 1 : 0);
