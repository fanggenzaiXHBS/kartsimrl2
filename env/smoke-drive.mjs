import { loadKartSimWorld } from "./world.mjs";
import { buildTrackProvider } from "./provider.mjs";
import { KartSimEnv } from "./env.mjs";

const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const env = new KartSimEnv({ world, provider, seed: 3 });
env.reset({ mode: 1 });
const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
function control() {
  const v = env.vehicle;
  const route = world.track.getRouteState(v);
  const s = provider.wrap(route.distance);
  const c = provider.sample(s + 6);
  const delta = { x: v.body.position.x - c.position.x,
    y: v.body.position.y - c.position.y, z: v.body.position.z - c.position.z };
  const fwd = c.forward;
  const yawErr = Math.atan2(dot(fwd, v.body.right), dot(fwd, v.body.forward));
  return { yawErr, delta, s };
}
let steps = 0;
let maxSpeed = 0;
let maxGauge = 0;
for (let i = 0; i < 3000; i += 1) {
  const { yawErr } = control();
  const ctl = -yawErr * 2.0;
  const dir = ctl > 0.03 ? 2 : ctl < -0.03 ? 1 : 0;
  const step = env.step([dir, 0, 0, 0, 0]);
  steps += 1;
  const info = env.info();
  maxSpeed = Math.max(maxSpeed, info.speed);
  maxGauge = Math.max(maxGauge, env.vehicle.mainGaugeRatio());
  if (step.terminated) break;
}
const info = env.info();
console.log(JSON.stringify({ steps, maxSpeed: +maxSpeed.toFixed(1), maxGauge: +maxGauge.toFixed(3),
  ...info, spawn: env.spawn.kind }));
