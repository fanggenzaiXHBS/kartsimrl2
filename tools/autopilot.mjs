/**
 * Rule-based pure-pursuit driver. Validation aid only: it is never used as a
 * training signal or demonstration (the trainer is pure PPO from scratch).
 *
 * usage: node --import ./env/register-raw.mjs --import tsx tools/autopilot.mjs [--episodes N] [--out log.json]
 */
import fs from "node:fs";
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv, DECISION_MS } from "../env/env.mjs";

const args = process.argv.slice(2);
const getArg = (name, fallback) => {
  const index = args.indexOf(name);
  return index >= 0 ? args[index + 1] : fallback;
};
const episodes = Number(getArg("--episodes", "1"));
const outPath = getArg("--out", "");
const maxSpeed = Number(getArg("--max-speed", "55"));
const latAccel = Number(getArg("--lat-accel", "16"));
const driftCorners = getArg("--drift", "0") === "1";
// Keep the same simulated-time budget when the decision interval changes.
const maxSteps = Number(getArg("--max-steps", String(Math.ceil(9000 * 32 / DECISION_MS))));

const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);

function plan(env) {
  const v = env.vehicle;
  const route = world.track.getRouteState(v);
  const s = provider.wrap(route.distance);
  const speed = Math.max(0, v.displaySpeedKmh() / 3.6);
  const lookahead = Math.max(8, Math.min(45, speed * 0.55));
  const target = provider.sample(s + lookahead);
  const delta = {
    x: target.position.x - v.body.position.x,
    y: target.position.y - v.body.position.y,
    z: target.position.z - v.body.position.z,
  };
  const side = dot(delta, v.body.right);
  const forward = dot(delta, v.body.forward);
  const angle = Math.atan2(side, Math.max(0.5, forward));
  let direction = 0;
  if (angle > 0.012) direction = 1;
  else if (angle < -0.012) direction = 2;

  let worstCurvature = 0;
  for (let ahead = 6; ahead <= 55; ahead += 7) {
    const sample = provider.sample(s + ahead);
    worstCurvature = Math.max(worstCurvature, Math.abs(sample.curvature));
  }
  const cornerSpeed = Math.min(maxSpeed, Math.sqrt(latAccel / Math.max(1e-4, worstCurvature)));
  let throttle = 0;
  if (speed > cornerSpeed * 1.12) throttle = 2;
  else if (speed > cornerSpeed * 0.97) throttle = 1;
  const drift = driftCorners && worstCurvature > 0.02 && speed > 18 ? 1 : 0;
  const nitro = v.state.nitro > 0 && worstCurvature < 0.004 && speed > 30 ? 1 : 0;
  return { action: [direction, throttle, drift, nitro, 0], speed, cornerSpeed,
    angle, curvature: worstCurvature };
}

const results = [];
for (let ep = 0; ep < episodes; ep += 1) {
  const env = new KartSimEnv({ world, provider, seed: 11 + ep });
  env.rewardGaugeBonus = false;
  env.reset({ mode: 1 });
  const actions = [];
  let planInfo;
  for (let step = 0; step < maxSteps; step += 1) {
    planInfo = plan(env);
    actions.push(planInfo.action);
    const result = env.step(planInfo.action);
    if (result.terminated) break;
  }
  const info = env.info();
  results.push({ episode: ep, finished: info.finished, finishTimeMs: info.finishTimeMs,
    failed: info.failed, failReason: info.failReason, distance: +info.raceDistance.toFixed(1),
    steps: info.steps, wallTicks: info.wallTicks, speed: +info.speed.toFixed(1),
    lastPlan: { cornerSpeed: +planInfo.cornerSpeed.toFixed(1), curv: +planInfo.curvature.toFixed(3) },
    actions });
  const row = results[results.length - 1];
  console.log(JSON.stringify({ ...row, actions: undefined }));
  if (outPath && info.finished) {
    fs.writeFileSync(outPath, JSON.stringify({ version: 1, stage: 0, track: "village_R01",
      decisionMs: DECISION_MS,
      spawn: env.spawn, actions, finishTimeMs: info.finishTimeMs, wallTicks: info.wallTicks }));
  }
}
