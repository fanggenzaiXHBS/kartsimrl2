/**
 * Bend lab: local search over the key sequence of one track segment.
 *
 * Diagnostic tool. It answers "is there any key sequence through this part of
 * the track that is faster than what the policy does?" by searching directly
 * in action space from a snapshot of the policy's own race (see
 * state-snapshot.mjs): the keys of the segment are open-loop, everything
 * before and after is the policy. A candidate is scored by the time it takes
 * to reach a checkpoint some distance past the segment, with the nitro and
 * gauge stock left at the checkpoint priced in, so a plan cannot look good by
 * spending stock the policy would still need.
 *
 * The search never reads the benchmark record; it starts from the policy's
 * own trajectory. Its output is a diagnosis (how much is on the table, and
 * which keys achieve it), not a reported result.
 *
 * usage:
 *   KART_DECISION_MS=16 node --import ./env/register-raw.mjs --import tsx \
 *     tools/bend-lab.mjs <policy.json> --s0 2050 --s1 2260 [--lap 1] \
 *     [--tail 120] [--evals 600] [--seconds 0] [--seed 1] [--out best.json]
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
  console.error("usage: bend-lab.mjs <policy.json> --s0 <m> --s1 <m> [--lap 1] [--tail 120] " +
    "[--evals 600] [--seconds 0] [--seed 1] [--out best.json]");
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
// A candidate may not arrive at the checkpoint with less nitro/gauge stock
// than the policy's own run (within the tolerance, in slots): the checkpoint
// time alone would reward a plan for spending stock the policy still needs.
// Extra stock is not credited either, so the search looks for pure time.
const GAS_TOLERANCE = Number(opt("gas-tol", 0.15));
const WALL_MS = Number(opt("wall-ms", 50));
const HEAD_SETS = [[0, 1, 2, 3], [0, 1, 2], [0, 1], [0, 1], [0, 1]];
const HEAD_WEIGHTS = [0.3, 0.25, 0.3, 0.075, 0.075];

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
// The window and the checkpoint are measured in total route distance, so a
// tail that crosses the start/finish line does not re-enter the window.
const windowEnd = routeS() - lapS() + S1;
const checkpoint = windowEnd + TAIL;

// 2. Baseline: the policy's own keys through the segment and on to the checkpoint.
const baseline = [];
let baselineMs = null;
let baselineGas = 0;
{
  let stuck = 0;
  while (baselineMs === null && !env.finished && !env.failed && baseline.length < 4000) {
    const action = policy.act(env.obs);
    const inWindow = routeS() < windowEnd;
    if (inWindow) baseline.push(action);
    const d0 = routeS();
    const t0 = env.nowMs;
    env.step(action);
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
const H = baseline.length;
const scoreOf = (ms, gas, walls) => (gas >= baselineGas - GAS_TOLERANCE ? ms + WALL_MS * walls : 1e9);

function evaluate(seq, record = null) {
  restoreEnv(env, snap);
  const walls0 = env.totalWallTicks;
  let minKmh = Infinity;
  let step = 0;
  const maxSteps = H + 1500;
  while (!env.finished && !env.failed && step < maxSteps) {
    const action = step < H ? seq[step] : policy.act(env.obs);
    if (record) record.push({ ...telemetry(), a: action.join("") });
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
      return { ms, gas: stock, walls, minKmh, score: scoreOf(ms, stock, walls), steps: step };
    }
    if (kmh < 5) {
      // Launching from standstill also passes through "below 5 km/h": keep
      // stepping only while the kart really stays that slow.
      let slow = 0;
      while (slow < 150 && !env.finished && !env.failed &&
             env.vehicle.runtime.cachedDisplaySpeedKmh < 5) {
        env.step(step < H ? seq[step] : policy.act(env.obs));
        step += 1;
        slow += 1;
      }
      if (slow >= 150) break;
    }
  }
  return { ms: Infinity, gas: 0, walls: env.totalWallTicks - walls0, minKmh, score: 1e9, steps: step };
}

const baselineRun = evaluate(baseline);
const baseScore = baselineRun.score;
if (Math.abs(baselineRun.ms - baselineMs) > 1e-6) {
  console.error(`baseline mismatch: replay ${baselineRun.ms} vs ${baselineMs}`);
  process.exit(1);
}

// 3. (1+1) evolution strategy with structured key mutations.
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
const copySeq = (seq) => seq.map((a) => a.slice());
const logLength = () => Math.min(H, Math.round(Math.exp(rand() * Math.log(60))));

function mutate(seq) {
  const out = copySeq(seq);
  const count = rand() < 0.15 ? 2 : 1;
  for (let c = 0; c < count; c += 1) {
    const r = rand();
    if (r < 0.45) {
      // Set one head over a random interval to a different value.
      const h = pickHead();
      const i = randInt(H);
      const len = logLength();
      const set = HEAD_SETS[h];
      let v = set[randInt(set.length)];
      if (v === out[i][h]) v = set[(set.indexOf(v) + 1) % set.length];
      for (let k = i; k < Math.min(H, i + len); k += 1) out[k][h] = v;
    } else if (r < 0.65) {
      // Move one change point of one head by a few decisions.
      const h = pickHead();
      const edges = [];
      for (let k = 1; k < H; k += 1) if (out[k][h] !== out[k - 1][h]) edges.push(k);
      if (edges.length) {
        const at = edges[randInt(edges.length)];
        const shift = (rand() < 0.5 ? -1 : 1) * (1 + randInt(8));
        const lo = Math.max(0, Math.min(at, at + shift));
        const hi = Math.min(H, Math.max(at, at + shift));
        const v = out[at - 1][h];
        for (let k = lo; k < hi; k += 1) out[k][h] = v;
      }
    } else if (r < 0.8) {
      // Insert a short tap (throttle lift or drift tap are what open boost windows).
      const h = rand() < 0.5 ? 1 : 2;
      const i = randInt(H);
      const len = 1 + randInt(4);
      const set = HEAD_SETS[h];
      let v = set[randInt(set.length)];
      if (v === out[i][h]) v = set[(set.indexOf(v) + 1) % set.length];
      for (let k = i; k < Math.min(H, i + len); k += 1) out[k][h] = v;
    } else if (r < 0.9) {
      // Revert an interval to the policy's own keys.
      const i = randInt(H);
      const len = logLength();
      for (let k = i; k < Math.min(H, i + len); k += 1) out[k] = baseline[k].slice();
    } else {
      // Swap the timing of two adjacent runs of one head.
      const h = pickHead();
      const edges = [];
      for (let k = 1; k < H; k += 1) if (out[k][h] !== out[k - 1][h]) edges.push(k);
      if (edges.length >= 2) {
        const j = randInt(edges.length - 1);
        const a = edges[j];
        const b = edges[j + 1];
        const v1 = out[a - 1][h];
        const v2 = out[a][h];
        for (let k = a; k < b; k += 1) out[k][h] = v1;
        const len = Math.min(H - b, b - a);
        for (let k = b; k < b + len; k += 1) out[k][h] = v2;
      }
    }
  }
  return out;
}

let best = copySeq(baseline);
let bestRun = baselineRun;
let evals = 0;
let accepted = 0;
const t0 = performance.now();
const history = [];
while (evals < MAX_EVALS || (MAX_SECONDS > 0 && (performance.now() - t0) / 1000 < MAX_SECONDS)) {
  if (MAX_EVALS <= 0) break;
  const candidate = mutate(best);
  const run = evaluate(candidate);
  evals += 1;
  if (run.score < bestRun.score - 1e-9) {
    best = candidate;
    bestRun = run;
    accepted += 1;
    history.push({ eval: evals, ms: +run.ms.toFixed(1), score: +run.score.toFixed(1),
      gas: +run.gas.toFixed(2), walls: run.walls });
  }
  if (evals % 100 === 0) {
    console.log(`[bend-lab] s0=${S0} s1=${S1} lap=${LAP_TARGET} seed=${SEED} evals=${evals} ` +
      `best=${bestRun.ms.toFixed(1)} ms (base ${baselineMs.toFixed(1)}, ` +
      `gain ${(baselineMs - bestRun.ms).toFixed(1)}) accepted=${accepted}`);
  }
  if (MAX_SECONDS > 0 && (performance.now() - t0) / 1000 >= MAX_SECONDS) break;
}

const trace = [];
const finalRun = evaluate(best, trace);
const result = {
  s0: S0, s1: S1, lap: LAP_TARGET, tail: TAIL, seed: SEED, H, evals, accepted,
  baselineMs: +baselineMs.toFixed(1), baselineGas: +baselineGas.toFixed(2),
  baselineScore: +baseScore.toFixed(1), baselineMinKmh: +baselineRun.minKmh.toFixed(1),
  bestMs: +finalRun.ms.toFixed(1), bestScore: +finalRun.score.toFixed(1),
  bestGas: +finalRun.gas.toFixed(2), bestWalls: finalRun.walls,
  bestMinKmh: +finalRun.minKmh.toFixed(1),
  gainMs: +(baselineMs - finalRun.ms).toFixed(1), scoreGainMs: +(baseScore - finalRun.score).toFixed(1),
  history, sequence: best.map((a) => a.join("")), baselineSequence: baseline.map((a) => a.join("")),
  trace,
};
if (OUT) fs.writeFileSync(OUT, JSON.stringify(result));
console.log(JSON.stringify({ s0: S0, s1: S1, lap: LAP_TARGET, seed: SEED, H, evals, accepted,
  baselineMs: result.baselineMs, bestMs: result.bestMs, gainMs: result.gainMs,
  scoreGainMs: result.scoreGainMs, bestWalls: result.bestWalls,
  bestMinKmh: result.bestMinKmh, out: OUT }));
