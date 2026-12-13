/**
 * Robustness evaluation: the policy's race under random key noise.
 *
 * Each race starts from the official grid (slot 0) and, with probability
 * `noise` per decision, one random head is overridden by a random key for one
 * to three decisions. The same noise sequence is used for every policy (the
 * generator is seeded by race index), so two policies are compared on the
 * same disturbances. A policy that is only fast on its one nominal
 * trajectory tends to hit a wall here; a robust one does not.
 *
 * usage:
 *   KART_DECISION_MS=16 node --import ./env/register-raw.mjs --import tsx \
 *     tools/noise-eval.mjs <policy.json> [races=16] [noise=0.03] [seed=1]
 */
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv, DECISION_MS } from "../env/env.mjs";
import { loadPolicy } from "./policy-js.mjs";

const [policyPath, racesArg, noiseArg, seedArg] = process.argv.slice(2);
if (!policyPath) {
  console.error("usage: noise-eval.mjs <policy.json> [races=16] [noise=0.03] [seed=1]");
  process.exit(2);
}
const RACES = Number(racesArg ?? 16);
const NOISE = Number(noiseArg ?? 0.03);
const SEED = Number(seedArg ?? 1);
const HEAD_SETS = [[0, 1, 2, 3], [0, 1, 2], [0, 1], [0, 1], [0, 1]];
// The environment's own race time limit (240 s). A lower cap used to count
// slow-but-running races as failures: at 3 % noise the 1:37.1 policy needs
// 106-117 s, and a 7000-step (112 s) cap cut five of sixteen races off.
const MAX_STEPS = Math.ceil(240_000 / DECISION_MS);

const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const policy = loadPolicy(policyPath);
const LAP = provider.lapLength;
const rows = [];
for (let race = 0; race < RACES; race += 1) {
  let state = (SEED * 1000003 + race * 7919) >>> 0;
  const rand = () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const env = new KartSimEnv({ world, provider, seed: 1 });
  env.reset({ mode: 3, seed: 1, spawn: { kind: "start", s: 0, lane: 0, speed: 0, nitro: 0,
    instant: 0, gauge: 0, lap: 0, startWindow: true, startSlot: 0 } });
  let steps = 0;
  let noisyLeft = 0;
  let noisyHead = 0;
  let noisyValue = 0;
  let overrides = 0;
  while (!env.finished && !env.failed && steps < MAX_STEPS) {
    const action = policy.act(env.obs);
    if (noisyLeft > 0) {
      noisyLeft -= 1;
    } else if (rand() < NOISE) {
      noisyHead = Math.floor(rand() * 5);
      const set = HEAD_SETS[noisyHead];
      noisyValue = set[Math.floor(rand() * set.length)];
      noisyLeft = Math.floor(rand() * 3);
      overrides += 1;
    }
    if (noisyLeft > 0) action[noisyHead] = noisyValue;
    env.step(action);
    steps += 1;
  }
  const info = env.info();
  rows.push({ race, finished: env.finished, finishMs: env.finished ? env.finishTimeMs : null,
    walls: env.totalWallTicks, overrides, failReason: env.failed ? env.failReason : null,
    lap: info.lap, endS: Math.round(info.raceDistance - Math.max(0, info.lap - 1) * LAP) });
}
const times = rows.filter((r) => r.finished).map((r) => r.finishMs);
const scored = rows.map((r) => (r.finished ? r.finishMs : 240000));
console.log(JSON.stringify({ policy: policyPath, races: RACES, noise: NOISE, seed: SEED,
  finished: times.length, meanMs: Math.round(scored.reduce((a, b) => a + b, 0) / RACES),
  meanFinishMs: times.length ? Math.round(times.reduce((a, b) => a + b, 0) / times.length) : null,
  racesWithWalls: rows.filter((r) => r.walls > 0).length,
  walls: rows.reduce((a, r) => a + r.walls, 0),
  times: rows.map((r) => r.finishMs), wallTicks: rows.map((r) => r.walls),
  dnf: rows.filter((r) => !r.finished).map((r) => ({ race: r.race, reason: r.failReason,
    lap: r.lap, s: r.endS })) }));
