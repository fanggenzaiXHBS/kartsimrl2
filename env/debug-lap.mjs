import { loadKartSimWorld } from "./world.mjs";
import { buildTrackProvider } from "./provider.mjs";
import { KartSimEnv } from "./env.mjs";
const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
for (const s of [provider.lapLength - 30, provider.lapLength * 2 - 40]) {
  const env = new KartSimEnv({ world, provider, seed: 5 });
  const lap = Math.floor(s / provider.lapLength) + 1;
  env.reset({ mode: 3, spawn: { kind: "mid", s, lane: 0, speed: 30, nitro: 1,
    instant: 0, gauge: 0.3, startWindow: false, lap } });
  const rows = [];
  for (let i = 0; i < 400; i += 1) {
    const step = env.step([0, 0, 1, 0, 0]);
    if (i % 20 === 0) {
      const r = world.track.getRouteState(env.vehicle);
      rows.push({ i, s: +r.distance.toFixed(1), lap: r.lap, done: step.terminated });
    }
    if (step.terminated) break;
  }
  const info = env.info();
  console.log(JSON.stringify({ from: s, info: { lap: info.lap, d: +info.raceDistance.toFixed(1),
    fin: info.finished, failed: info.failed, why: info.failReason, t: info.finishTimeMs },
    rows: rows.slice(0, 4) }));
}
