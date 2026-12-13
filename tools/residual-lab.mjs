/**
 * Residual lab: closed-loop local search over a few "override zones".
 *
 * Like bend-lab.mjs this is a diagnostic that asks how much faster a part of
 * the track could be driven, starting from the policy's own race and never
 * reading the benchmark record. The search space is the policy itself plus a
 * short list of zones, each of which overrides one or two heads while the
 * kart is inside a stretch of track (route distance, lap-local). The policy
 * stays in the loop, so it keeps steering and reacting; the zones only change
 * the few decisions that matter (a throttle tap that opens a mini-boost
 * window, an earlier drift, a later nitro press).
 *
 * Zones are indexed by position rather than by time on purpose: "drift from
 * here to here" is a rule the network can learn from its own observation,
 * while "drift for the next 21 decisions" is not.
 *
 * The best candidate's observations and keys can be written out as imitation
 * data (--data), which is how a result found here gets into the network: the
 * policy is then trained on its own closed-loop states.
 *
 * The checkpoint is the segment end plus --tail metres. A short tail makes
 * the search blind to what the changed trajectory does further on: with these
 * policies a zone that gained 47 ms to s 2920 crashed the kart 450 m later.
 * Use a long tail, and check every candidate over a full race with
 * tools/zones-race.mjs.
 *
 * usage:
 *   KART_DECISION_MS=16 node --import ./env/register-raw.mjs --import tsx \
 *     tools/residual-lab.mjs <policy.json> --s0 2050 --s1 2260 [--lap 1] \
 *     [--tail 120] [--evals 600] [--seconds 0] [--seed 1] [--out best.json] \
 *     [--data] [--noise 0.03] [--repeats 4]
 */
import fs from "node:fs";
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv, DECISION_MS } from "../env/env.mjs";
import { loadPolicy } from "./policy-js.mjs";
import { snapshotEnv, restoreEnv } from "./state-snapshot.mjs";

const argv = process.argv.slice(2);
const policyPath = argv[0];
const opt = (name, fallback) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : fallback;
};
if (!policyPath || argv.indexOf("--s0") < 0 || argv.indexOf("--s1") < 0) {
  console.error("usage: residual-lab.mjs <policy.json> --s0 <m> --s1 <m> [--lap 1] [--tail 120] " +
    "[--evals 600] [--seconds 0] [--seed 1] [--out best.json] [--data] [--noise 0.03] [--repeats 4] " +
    "[--seed-zones '<json>']");
  process.exit(2);
}
const S0 = Number(opt("s0"));
const S1 = Number(opt("s1"));
const LAP_TARGET = Number(opt("lap", 1));
const TAIL = Number(opt("tail", 120));
const MAX_EVALS = Number(opt("evals", 600));
const MAX_SECONDS = Number(opt("seconds", 0));
const SEED = Number(opt("seed", 1));
const OUT = opt("out", null);
const WRITE_DATA = argv.includes("--data");
// Imitation data: NOISE is the probability per decision of pressing one random
// key for up to three decisions, so the recorded states spread around the
// planned trajectory; the label is always what the improved controller would
// press at the state that was actually visited.
const NOISE = Number(opt("noise", 0));
const REPEATS = Number(opt("repeats", 1));
// A candidate may not arrive at the checkpoint with less nitro/gauge stock
// than the policy's own run (within the tolerance, in slots): the checkpoint
// time alone would reward a plan for spending stock the policy still needs.
const GAS_TOLERANCE = Number(opt("gas-tol", 0.15));
const WALL_MS = Number(opt("wall-ms", 50));
const MAX_ZONES = Number(opt("max-zones", 12));
// Optional starting point for the search: a JSON array of
// {"from": <m>, "to": <m>, "heads": "drift=1,dir=1"} zones. The first
// evaluation is the seed itself, so a seed that is worse than the policy is
// simply discarded.
const SEED_ZONES = opt("seed-zones", null);
const HEAD_SETS = [[0, 1, 2, 3], [0, 1, 2], [0, 1], [0, 1], [0, 1]];
// Which heads a new zone is most likely to touch: the boost/drift keys are
// where a few decisions change the trajectory most.
const HEAD_WEIGHTS = [0.15, 0.3, 0.3, 0.125, 0.125];

const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const policy = loadPolicy(policyPath);
const LAP = provider.lapLength;
const env = new KartSimEnv({ world, provider, seed: 1 });
env.reset({ mode: 3, seed: 1, spawn: { kind: "start", s: 0, lane: 0, speed: 0, nitro: 0,
  instant: 0, gauge: 0, lap: 0, startWindow: true, startSlot: 0 } });

const track = world.track;
const routeS = () => track.getRouteState(env.vehicle).distance;
const lapS = () => { const rs = track.getRouteState(env.vehicle); return rs.distance - Math.max(0, rs.lap - 1) * LAP; };
const currentLap = () => track.getRouteState(env.vehicle).lap;
const gas = () => {
  const v = env.vehicle;
  const cap = Math.max(1, v.tuning.driftMaxGauge);
  return (v.state.nitro ?? 0) + ((v.runtime.committedGauge ?? 0) + (v.runtime.pendingGauge ?? 0)) / cap +
    0.5 * (v.runtime.instantGauge ?? 0) / Math.max(1, v.tuning.instAccelGaugeLength);
};
const telemetry = () => {
  const v = env.vehicle;
  const b = v.body;
  const r = v.runtime;
  const cross = b.forward.x * b.linearVelocity.z - b.forward.z * b.linearVelocity.x;
  const dot = b.forward.x * b.linearVelocity.x + b.forward.z * b.linearVelocity.z;
  const c = provider.sample(Math.max(0, Math.min(LAP, lapS())));
  const lateral = (b.position.x - c.position.x) * c.right.x + (b.position.y - c.position.y) * c.right.y +
    (b.position.z - c.position.z) * c.right.z;
  return { s: +lapS().toFixed(1), kmh: +(r.cachedDisplaySpeedKmh ?? 0).toFixed(1),
    slip: +(Math.atan2(cross, dot) * 180 / Math.PI).toFixed(1), ps: r.physicsState,
    slide: !!(r.oneSubstepDrift || r.activeDrift), gas: +gas().toFixed(2),
    lateral: +lateral.toFixed(2), walls: env.totalWallTicks };
};

// 1. Run the policy to the start of the segment.
let guard = 0;
while (!(currentLap() >= LAP_TARGET && lapS() >= S0) && !env.finished && !env.failed && guard < 20000) {
  env.step(policy.act(env.obs));
  guard += 1;
}
if (env.finished || env.failed || !(currentLap() >= LAP_TARGET && lapS() >= S0)) {
  console.error("segment start not reached");
  process.exit(1);
}
const snap = snapshotEnv(env);
const startMs = env.nowMs;
const windowEnd = routeS() - lapS() + S1;
const checkpoint = windowEnd + TAIL;
const startDistance = routeS();
// Zones may reach a little outside the segment on either side.
const ZONE_LO = S0 - 20;
const ZONE_HI = S1 + 20;

// 2. Baseline: the policy alone, to the checkpoint.
let baselineMs = null;
let baselineGas = 0;
let H = 0;
{
  let stuck = 0;
  let step = 0;
  while (baselineMs === null && !env.finished && !env.failed && step < 4000) {
    const d0 = routeS();
    const t0 = env.nowMs;
    if (d0 < windowEnd) H += 1;
    env.step(policy.act(env.obs));
    step += 1;
    const d1 = routeS();
    if (d1 >= checkpoint && d1 > d0) {
      baselineMs = t0 - startMs + ((checkpoint - d0) / (d1 - d0)) * DECISION_MS;
      baselineGas = gas();
    }
    stuck = env.vehicle.runtime.cachedDisplaySpeedKmh < 5 ? stuck + 1 : 0;
    if (stuck > 150) break;
  }
}
if (baselineMs === null) {
  console.error("baseline did not reach the checkpoint");
  process.exit(1);
}

const overrideAt = (zones, s, action) => {
  for (let i = 0; i < zones.length; i += 1) {
    const z = zones[i];
    if (s >= z.a && s < z.b) {
      for (const [h, v] of z.heads) action[h] = v;
    }
  }
  return action;
};

function evaluate(zones, record = null) {
  restoreEnv(env, snap);
  const walls0 = env.totalWallTicks;
  let minKmh = Infinity;
  let step = 0;
  const maxSteps = H + 1900;
  while (!env.finished && !env.failed && step < maxSteps) {
    const s = lapS();
    const action = overrideAt(zones, s, policy.act(env.obs));
    if (record) record.push({ ...telemetry(), a: action.join(""), step });
    const d0 = routeS();
    const t0 = env.nowMs;
    env.step(action);
    step += 1;
    const d1 = routeS();
    const kmh = env.vehicle.runtime.cachedDisplaySpeedKmh;
    if (kmh < minKmh) minKmh = kmh;
    if (d1 >= checkpoint && d1 > d0) {
      const ms = t0 - startMs + ((checkpoint - d0) / (d1 - d0)) * DECISION_MS;
      const walls = env.totalWallTicks - walls0;
      const stock = gas();
      const score = stock >= baselineGas - GAS_TOLERANCE ? ms + WALL_MS * walls : 1e9;
      return { ms, gas: stock, walls, minKmh, score, steps: step };
    }
    if (kmh < 5) {
      // Launching from standstill also passes through "below 5 km/h": keep
      // stepping only while the kart really stays that slow.
      let slow = 0;
      while (slow < 150 && !env.finished && !env.failed &&
             env.vehicle.runtime.cachedDisplaySpeedKmh < 5) {
        env.step(overrideAt(zones, lapS(), policy.act(env.obs)));
        step += 1;
        slow += 1;
      }
      if (slow >= 150) break;
    }
  }
  return { ms: Infinity, gas: 0, walls: env.totalWallTicks - walls0, minKmh, score: 1e9, steps: step };
}

const baselineRun = evaluate([]);
if (Math.abs(baselineRun.ms - baselineMs) > 1e-6) {
  console.error(`baseline mismatch: replay ${baselineRun.ms} vs ${baselineMs}`);
  process.exit(1);
}

// 3. (1+1) evolution strategy over zones.
let rngState = (SEED * 2654435761) >>> 0;
const rand = () => {
  rngState = (rngState + 0x6D2B79F5) >>> 0;
  let t = rngState;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const randInt = (n) => Math.floor(rand() * n);
const pickHead = () => {
  let r = rand();
  for (let h = 0; h < HEAD_WEIGHTS.length; h += 1) {
    r -= HEAD_WEIGHTS[h];
    if (r <= 0) return h;
  }
  return 0;
};
const SPAN = ZONE_HI - ZONE_LO;
// Zone length in metres: most are short (a tap is a couple of metres, a
// drift phase tens of metres).
const logLen = (max) => Math.max(1, Math.exp(rand() * Math.log(max)));
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const cloneZones = (zones) => zones.map((z) => ({ a: z.a, b: z.b, heads: z.heads.map((p) => p.slice()) }));

function mutate(zones) {
  const out = cloneZones(zones);
  const r = rand();
  if (out.length === 0 || (r < 0.4 && out.length < MAX_ZONES)) {
    // Add a zone: one head, or two heads together (throttle + drift is the
    // pair that opens and closes boost windows).
    const a = ZONE_LO + rand() * SPAN;
    const b = a + logLen(70);
    const heads = [[pickHead(), 0]];
    const set0 = HEAD_SETS[heads[0][0]];
    heads[0][1] = set0[randInt(set0.length)];
    if (rand() < 0.3) {
      let h2 = pickHead();
      if (h2 === heads[0][0]) h2 = (h2 + 1) % 5;
      const set2 = HEAD_SETS[h2];
      heads.push([h2, set2[randInt(set2.length)]]);
    }
    out.push({ a, b, heads });
  } else if (r < 0.5) {
    out.splice(randInt(out.length), 1);
  } else if (r < 0.68) {
    const z = out[randInt(out.length)];
    const shift = (rand() < 0.5 ? -1 : 1) * (1 + rand() * 15);
    z.a = clamp(z.a + shift, ZONE_LO, ZONE_HI - 1);
    z.b = clamp(z.b + shift, z.a + 1, ZONE_HI);
  } else if (r < 0.82) {
    // Move one end of a zone.
    const z = out[randInt(out.length)];
    const delta = (rand() < 0.5 ? -1 : 1) * (1 + rand() * 15);
    if (rand() < 0.5) z.a = clamp(z.a + delta, ZONE_LO, z.b - 1);
    else z.b = clamp(z.b + delta, z.a + 1, ZONE_HI);
  } else if (r < 0.94) {
    const z = out[randInt(out.length)];
    const [h, v] = z.heads[randInt(z.heads.length)];
    const set = HEAD_SETS[h];
    z.heads[z.heads.findIndex((p) => p[0] === h)] = [h, set[(set.indexOf(v) + 1 + randInt(set.length - 1)) % set.length]];
  } else if (out.length >= 2) {
    // Align one zone with another (timing relative to another override).
    const x = out[randInt(out.length)];
    const y = out[randInt(out.length)];
    const len = x.b - x.a;
    x.a = clamp(y.a + (rand() * 12 - 6), ZONE_LO, ZONE_HI - 1);
    x.b = Math.min(ZONE_HI, x.a + len);
  }
  return out;
}

let best = [];
let bestRun = baselineRun;
if (SEED_ZONES) {
  const names = ["dir", "thr", "drift", "nitro", "inst"];
  for (const z of JSON.parse(SEED_ZONES)) {
    const heads = z.heads.split(",").map((part) => {
      const [name, value] = part.trim().split("=");
      return [names.indexOf(name), Number(value)];
    });
    best.push({ a: z.from, b: z.to, heads });
  }
  const run = evaluate(best);
  console.log(`[residual-lab] seed zones: ${run.ms.toFixed(1)} ms (base ${baselineMs.toFixed(1)}, ` +
    `gain ${(baselineMs - run.ms).toFixed(1)}), score ${run.score}`);
  if (run.score < bestRun.score - 1e-9) bestRun = run;
  else { best = []; console.log("[residual-lab] seed is not better than the policy; discarded"); }
}
let evals = 0;
let accepted = 0;
const t0 = performance.now();
const history = [];
while (evals < MAX_EVALS) {
  const candidate = mutate(best);
  const run = evaluate(candidate);
  evals += 1;
  if (run.score < bestRun.score - 1e-9) {
    best = candidate;
    bestRun = run;
    accepted += 1;
    history.push({ eval: evals, ms: +run.ms.toFixed(1), score: +run.score.toFixed(1),
      gas: +run.gas.toFixed(2), walls: run.walls, zones: best.length });
  }
  if (evals % 100 === 0) {
    console.log(`[residual-lab] s0=${S0} s1=${S1} lap=${LAP_TARGET} seed=${SEED} evals=${evals} ` +
      `best=${bestRun.ms.toFixed(1)} ms (base ${baselineMs.toFixed(1)}, ` +
      `gain ${(baselineMs - bestRun.ms).toFixed(1)}) zones=${best.length} accepted=${accepted}`);
  }
  if (MAX_SECONDS > 0 && (performance.now() - t0) / 1000 >= MAX_SECONDS) break;
}

const trace = [];
const finalRun = evaluate(best, trace);
const describe = (z) => ({ from: +z.a.toFixed(1), to: +z.b.toFixed(1), heads: z.heads.map(([h, v]) =>
  `${["dir", "thr", "drift", "nitro", "inst"][h]}=${v}`).join(",") });
const result = {
  s0: S0, s1: S1, lap: LAP_TARGET, tail: TAIL, seed: SEED, H, evals, accepted,
  baselineMs: +baselineMs.toFixed(1), baselineGas: +baselineGas.toFixed(2),
  baselineMinKmh: +baselineRun.minKmh.toFixed(1),
  bestMs: +finalRun.ms.toFixed(1), bestGas: +finalRun.gas.toFixed(2), bestWalls: finalRun.walls,
  bestMinKmh: +finalRun.minKmh.toFixed(1), gainMs: +(baselineMs - finalRun.ms).toFixed(1),
  zones: best.map(describe), history, trace,
};
if (WRITE_DATA) {
  // Imitation data: the observations of the improved closed-loop run and the
  // keys the improved controller presses at each of them. Observed states are
  // the policy's own (slightly shifted) states, so this is ordinary DAgger
  // data. The first repeat is the clean run; further repeats add action noise.
  result.data = { startDistance, obs: [], actions: [], noise: NOISE, repeats: REPEATS };
  for (let repeat = 0; repeat < REPEATS; repeat += 1) {
    restoreEnv(env, snap);
    let noiseState = (SEED * 7919 + repeat * 104729 + 17) >>> 0;
    const noiseRand = () => {
      noiseState = (noiseState + 0x6D2B79F5) >>> 0;
      let t = noiseState;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    let noisyLeft = 0;
    let noisyHead = 0;
    let noisyValue = 0;
    const limit = repeat === 0 ? finalRun.steps : finalRun.steps + 400;
    for (let step = 0; step < limit && routeS() < checkpoint && !env.failed; step += 1) {
      const label = overrideAt(best, lapS(), policy.act(env.obs));
      let action = label;
      if (repeat > 0) {
        if (noisyLeft > 0) {
          noisyLeft -= 1;
        } else if (noiseRand() < NOISE) {
          noisyHead = Math.floor(noiseRand() * 5);
          const set = HEAD_SETS[noisyHead];
          noisyValue = set[Math.floor(noiseRand() * set.length)];
          noisyLeft = Math.floor(noiseRand() * 3);
        }
        if (noisyLeft > 0) {
          action = label.slice();
          action[noisyHead] = noisyValue;
        }
      }
      result.data.obs.push(Array.from(env.obs, (x) => Math.fround(x)));
      result.data.actions.push(label.slice());
      env.step(action);
    }
  }
}
if (OUT) fs.writeFileSync(OUT, JSON.stringify(result));
console.log(JSON.stringify({ s0: S0, s1: S1, lap: LAP_TARGET, seed: SEED, H, evals, accepted,
  baselineMs: result.baselineMs, bestMs: result.bestMs, gainMs: result.gainMs,
  bestGas: result.bestGas, bestWalls: result.bestWalls, bestMinKmh: result.bestMinKmh,
  zones: result.zones, out: OUT }));
