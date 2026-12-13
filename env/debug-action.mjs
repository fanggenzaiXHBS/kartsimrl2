import { loadKartSimWorld } from "./world.mjs";
import { buildTrackProvider } from "./provider.mjs";
import { KartSimEnv } from "./env.mjs";
const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const env = new KartSimEnv({ world, provider, seed: 3 });
env.reset({ mode: 1 });
for (let i = 0; i < 12; i += 1) {
  const input = env.input.snapshot();
  const v = env.vehicle;
  console.log(i, "action", env.previousAction, "input", { f: input.forward, s: input.steer },
    "physicsState", v.runtime.physicsState, "locked", v.runtime.raceMotionLocked,
    "v", [v.body.linearVelocity.x.toFixed(2), v.body.linearVelocity.y.toFixed(2), v.body.linearVelocity.z.toFixed(2)],
    "speed", v.displaySpeedKmh().toFixed(1), "grounded", v.wheels.grounded);
  env.step([0, 0, 0, 0, 0]);
}
