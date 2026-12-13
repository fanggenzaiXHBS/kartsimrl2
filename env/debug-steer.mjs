import { loadKartSimWorld } from "./world.mjs";
import { buildTrackProvider } from "./provider.mjs";
import { KartSimEnv } from "./env.mjs";
const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const dot=(a,b)=>a.x*b.x+a.y*b.y+a.z*b.z;
function state(env) {
  const v = env.vehicle, r = world.track.getRouteState(v);
  const s = provider.wrap(r.distance), c = provider.sample(s);
  const d = { x: v.body.position.x-c.position.x, y: v.body.position.y-c.position.y, z: v.body.position.z-c.position.z };
  const right = c.right, fwd = c.forward;
  const yaw = Math.atan2(dot(fwd, v.body.right), dot(fwd, v.body.forward));
  return { s:+s.toFixed(1), lat:+dot(d,right).toFixed(2), yaw:+yaw.toFixed(3),
    vf:+v.runtime.localForwardSpeed.toFixed(1), g:v.wheels.grounded, ps:v.runtime.physicsState };
}
for (const [name, dir] of [["straight", 0], ["left", 1], ["right", 2]]) {
  const env = new KartSimEnv({ world, provider, seed: 3 });
  env.reset({ mode: 1 });
  const rows = [];
  for (let i = 0; i < 140; i += 1) {
    env.step([dir, 0, 0, 0, 0]);
    if (i % 28 === 27) rows.push(state(env));
  }
  console.log(name, JSON.stringify(rows));
}
