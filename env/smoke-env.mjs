import { loadKartSimWorld } from "./world.mjs";
import { buildTrackProvider } from "./provider.mjs";
import { KartSimEnv } from "./env.mjs";
import { OBS_DIM } from "./observation.mjs";

const t0 = performance.now();
const world = await loadKartSimWorld();
const t1 = performance.now();
const provider = buildTrackProvider(world.track, world.lapPath);
const t2 = performance.now();
console.log(JSON.stringify({ loadMs: Math.round(t1 - t0), providerMs: Math.round(t2 - t1),
  lapLength: provider.lapLength, obsDim: OBS_DIM }));

const env = new KartSimEnv({ world, provider, seed: 7 });
for (let ep = 0; ep < 4; ep += 1) {
  const reset = env.reset({ mode: ep === 0 ? 1 : 0 });
  let steps = 0;
  let totalReward = 0;
  const t = performance.now();
  const trace = [];
  while (true) {
    const action = [Math.floor(Math.random() * 4), Math.floor(Math.random() * 3),
      Math.random() < 0.5 ? 0 : 1, 0, 0];
    const step = env.step(action);
    steps += 1;
    totalReward += step.reward;
    if (steps % 100 === 0) trace.push({ step: steps, d: +env.info().raceDistance.toFixed(1),
      speed: +env.info().speed.toFixed(1) });
    if (step.terminated) break;
  }
  const dt = performance.now() - t;
  console.log(JSON.stringify({ ep, spawn: env.spawn.kind, s: +(env.spawn.s ?? 0).toFixed(1),
    steps, dtMs: Math.round(dt), msPerStep: +(dt / steps).toFixed(3),
    reward: +totalReward.toFixed(1), info: { ...env.info(), spawn: env.spawn.kind },
    trace: trace.slice(-2) }));
  if (ep > 0) break;
}
