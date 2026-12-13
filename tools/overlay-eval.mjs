/**
 * Rule-overlay evaluation of the deterministic policy (diagnostic only).
 *
 * Runs the exported policy closed-loop in the headless environment from the
 * official start, optionally forcing one decision rule on top of the policy's
 * action, and prints the finish time for the perturbed-start variants. The
 * overlays answer "how much is this behaviour worth if the policy did it?";
 * they are never used for training or as a reported result.
 *
 * usage:
 *   .venv/bin/python tools/live-browser/export-policy.py runs/<run>/best.pt /tmp/policy.json
 *   KART_DECISION_MS=16 node --import ./env/register-raw.mjs --import tsx \
 *     tools/overlay-eval.mjs /tmp/policy.json [overlay] [param] [--variants 8] [--only i]
 */
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv, DECISION_MS } from "../env/env.mjs";
import { loadPolicy } from "./policy-js.mjs";
import { resampleCentreline, minCurvatureOffsets } from "/tmp/kartdiag/mincurve-lib.mjs";

const args = process.argv.slice(2);
const flagIndex = args.indexOf("--variants");
const variantCount = flagIndex >= 0 ? Number(args[flagIndex + 1]) : 8;
// --only <i> runs just variant i (0..7), so several processes can share the
// eight variants. Variant 0 is slot 0 with no forced steering: the benchmark
// configuration.
const onlyIndex = args.indexOf("--only");
const only = onlyIndex >= 0 ? Number(args[onlyIndex + 1]) : -1;
const drop = new Set();
if (flagIndex >= 0) drop.add(flagIndex).add(flagIndex + 1);
if (onlyIndex >= 0) drop.add(onlyIndex).add(onlyIndex + 1);
const positional = args.filter((a, i) => !drop.has(i));
const policyPath = positional[0];
const overlayName = positional[1] ?? "none";
const param = positional[2] !== undefined ? Number(positional[2]) : undefined;
if (!policyPath) {
  console.error("usage: overlay-eval.mjs <policy.json> [overlay] [param] [--variants N]");
  process.exit(2);
}

const VARIANTS = [[0, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2], [0, 0], [1, 0]];
// Decisions at which the start perturbation forces a steering key. The
// trainer's 8-variant evaluation uses "3,4"; a different pair (e.g. "5,6")
// gives a fresh set for an unbiased comparison of two checkpoints.
const PERTURB_STEPS = (process.env.KART_PERTURB_STEPS ?? "3,4").split(",").map(Number);

const boosting = (runtime) => runtime.physicsState === 3 || runtime.physicsState === 4 ||
  runtime.physicsState === 10;

/** Each overlay: (action, env, state) -> action. `state` persists per episode. */
const OVERLAYS = {
  none: () => (action) => action,
  // Keep the throttle down while a booster still has more than `param` ms
  // left (a lift cancels the booster). Throttle head: 0 accelerate / 1 release
  // / 2 brake. The 88-wide observation cannot see the dual phase, so the
  // policy trades the remaining booster for a 0.5 s mini boost.
  "keep-boost": (p = 550) => (action, env) => {
    const runtime = env.vehicle.runtime;
    if (action[1] !== 0 && boosting(runtime) && (runtime.stateRemainingMs ?? 0) > p) {
      return [action[0], 0, action[2], action[3], action[4]];
    }
    return action;
  },
  // Lift the drift key for one decision when the gauge is full (pending charge
  // above the cap is discarded at commit).
  "release-full": (p = 0.98) => (action, env) => {
    const runtime = env.vehicle.runtime;
    const full = (runtime.committedGauge + runtime.pendingGauge) >=
      p * env.vehicle.tuning.driftMaxGauge;
    if (action[2] === 1 && full) return [action[0], action[1], 0, action[3], action[4]];
    return action;
  },
  // Release at full gauge, then immediately re-drift for `param` decisions.
  "redrift-full": (p = 0.98) => {
    let countdown = 0;
    let lastDir = 0;
    return (action, env) => {
      const runtime = env.vehicle.runtime;
      const full = (runtime.committedGauge + runtime.pendingGauge) >=
        p * env.vehicle.tuning.driftMaxGauge;
      if (action[2] === 1 && full && countdown === 0) {
        countdown = Math.max(1, Math.round(param ?? 6));
        return [action[0], action[1], 0, action[3], action[4]];
      }
      if (countdown > 0) {
        countdown -= 1;
        if (action[0] === 1 || action[0] === 2) lastDir = action[0];
        return [action[0] === 0 ? (lastDir || 1) : action[0], 0, 1, action[3], action[4]];
      }
      return action;
    };
  },
  // Hold nitro presses while the kart is sliding more than `param` (sin of the
  // slip angle): a booster is worth more on a straight than sideways.
  "nitro-straight": (p = 0.35) => (action, env, state) => {
    const runtime = env.vehicle.runtime;
    const sliding = Math.abs(runtime.localRightSpeed) /
      Math.max(1, Math.hypot(runtime.localForwardSpeed, runtime.localRightSpeed)) > p;
    if (sliding && action[3] === 1 && state.prev[3] === 1) return [action[0], action[1], action[2], 1, action[4]];
    return action;
  },
  // Tap the drift key with one steering key while the kart has no booster at
  // all, to open a short charge window (0.2 s trigger + 0.2 s at x3 weight).
  // `param` is the committed-gauge fraction below which the tap fires.
  "tap-slide": (p = 0.6) => {
    let hold = 0;
    let side = 1;
    return (action, env) => {
      const runtime = env.vehicle.runtime;
      const cap = env.vehicle.tuning.driftMaxGauge;
      if (hold > 0) {
        hold -= 1;
        return [action[0] === 0 ? side : action[0], 0, hold > 0 ? 1 : 0, action[3], action[4]];
      }
      const idle = runtime.physicsState === 0 && (env.vehicle.state.nitro ?? 0) === 0 &&
        runtime.driftDecay <= 0 && !runtime.activeDrift && !runtime.driftGaugeWindow &&
        runtime.committedGauge < p * cap && action[0] === 0;
      if (!idle) return action;
      side = side === 1 ? 2 : 1;
      hold = 2;
      return [side, 0, 1, action[3], action[4]];
    };
  },
  // Keep one booster in reserve: never start a nitro while two slots are
  // held. Diagnostic for "the kart runs dry in the slow sweepers because the
  // slot-rich corners burn the slots as cancelled quick taps".
  reserve: () => (action, env) => {
    if (action[3] === 1 && (env.vehicle.state.nitro ?? 0) >= 2) {
      return [action[0], action[1], action[2], 0, action[4]];
    }
    return action;
  },
  // Hold the last booster over the line: on the first lap, from local route
  // distance `param` (default 3300 m) to the finish line, do not start a nitro
  // while exactly one slot is held. Diagnostic for "the start straight of the
  // second lap is the one place where a slot is worth 0.3-0.65 s, and the
  // policy arrives there with nothing".
  "save-for-straight": (p = 3300) => (action, env) => {
    if (action[3] !== 1 || (env.vehicle.state.nitro ?? 0) !== 1) return action;
    const rs = env.world.track.getRouteState(env.vehicle);
    const local = rs.distance - Math.max(0, rs.lap - 1) * env.provider.lapLength;
    if (rs.lap === 1 && local >= p) return [action[0], action[1], action[2], 0, action[4]];
    return action;
  },
  // Steer toward a minimum-curvature line when the kart is more than
  // KART_LINE_THRESH metres away from it (target taken KART_LINE_AHEAD metres
  // ahead; `param` overrides the look-ahead). KART_LINE_MODE=always also
  // overrides steering that points the other way; default only fills in
  // decisions where the policy would coast. Diagnostic for "is a wider line
  // in the long bends worth anything with the policy's own drift timing?".
  line: (p) => {
    const ahead = Number.isFinite(p) ? p : Number(process.env.KART_LINE_AHEAD ?? 30);
    const threshold = Number(process.env.KART_LINE_THRESH ?? 1.5);
    const always = (process.env.KART_LINE_MODE ?? "idle") === "always";
    let provider = null;
    let table = null; // offset by route s (1 m bins)
    return (action, env) => {
      if (!table) {
        provider = env.provider;
        const cl = resampleCentreline(provider, 4);
        const off = minCurvatureOffsets(cl, 3);
        const lap = provider.lapLength;
        table = new Float64Array(Math.ceil(lap) + 2).fill(NaN);
        for (let i = 0; i < cl.length; i += 1) {
          const b = Math.round(cl[i].s);
          if (b >= 0 && b < table.length) table[b] = off[i];
        }
        // fill the route-compression gaps by nearest neighbour
        for (let i = 1; i < table.length; i += 1) if (Number.isNaN(table[i])) table[i] = table[i - 1];
        for (let i = table.length - 2; i >= 0; i -= 1) if (Number.isNaN(table[i])) table[i] = table[i + 1];
      }
      const rs = env.world.track.getRouteState(env.vehicle);
      const lap = provider.lapLength;
      const local = rs.distance - Math.max(0, rs.lap - 1) * lap;
      const c = provider.sample(local);
      const b = env.vehicle.body.position;
      const lateral = (b.x - c.position.x) * c.right.x + (b.y - c.position.y) * c.right.y +
        (b.z - c.position.z) * c.right.z;
      const idx = Math.min(table.length - 1, Math.max(0, Math.round(local + ahead)));
      const delta = table[idx] - lateral;
      if (Math.abs(delta) > threshold && (always || action[0] === 0)) {
        const want = delta > 0 ? 2 : 1;
        if (always || action[0] === 0) return [want, action[1], action[2], action[3], action[4]];
      }
      return action;
    };
  },
  // Approach a bend from a chosen lateral offset, then hand over to the policy
  // untouched. KART_ENTRY_Z0 = route s where the bend starts, KART_ENTRY_W =
  // length of the approach window (m), KART_ENTRY_T = target offset in metres
  // (+ = track right). During the window the kart is steered toward the target
  // when it is more than KART_ENTRY_THRESH (default 1 m) away and the policy
  // would coast (KART_ENTRY_MODE=always also overrides opposing steering).
  // Diagnostic for "does the policy's own cornering technique get faster from
  // a wider entry?".
  entry: () => {
    const z0 = Number(process.env.KART_ENTRY_Z0 ?? 2600);
    const w = Number(process.env.KART_ENTRY_W ?? 200);
    const target = Number(process.env.KART_ENTRY_T ?? 0);
    const threshold = Number(process.env.KART_ENTRY_THRESH ?? 1);
    const always = (process.env.KART_ENTRY_MODE ?? "idle") === "always";
    return (action, env) => {
      const rs = env.world.track.getRouteState(env.vehicle);
      const lap = env.provider.lapLength;
      const local = rs.distance - Math.max(0, rs.lap - 1) * lap;
      if (local < z0 - w || local > z0) return action;
      const c = env.provider.sample(local);
      const b = env.vehicle.body.position;
      const lateral = (b.x - c.position.x) * c.right.x + (b.y - c.position.y) * c.right.y +
        (b.z - c.position.z) * c.right.z;
      const delta = target - lateral;
      if (Math.abs(delta) > threshold && (always || action[0] === 0)) {
        return [delta > 0 ? 2 : 1, action[1], action[2], action[3], action[4]];
      }
      return action;
    };
  },
  // Steer into a wall for a few decisions at a chosen place: KART_WALL_S0 =
  // route s where the tap starts, KART_WALL_N = number of decisions to hold,
  // KART_WALL_SIDE = 1 (left) or 2 (right). Diagnostic for what a deliberate
  // wall hit pays (collision gauge refund + instant charge) and costs.
  walltap: () => {
    const s0 = Number(process.env.KART_WALL_S0 ?? 200);
    const n = Number(process.env.KART_WALL_N ?? 8);
    const side = Number(process.env.KART_WALL_SIDE ?? 1);
    let left = 0, lastS = -1;
    return (action, env) => {
      const rs = env.world.track.getRouteState(env.vehicle);
      const lap = env.provider.lapLength;
      const local = rs.distance - Math.max(0, rs.lap - 1) * lap;
      if (left <= 0 && local >= s0 && local < s0 + 40 && lastS < s0) { left = n; lastS = s0; }
      if (left > 0) {
        left -= 1;
        return [side, action[1], action[2], action[3], action[4]];
      }
      return action;
    };
  },
};

if (!OVERLAYS[overlayName]) {
  console.error(`unknown overlay ${overlayName}; have: ${Object.keys(OVERLAYS).join(", ")}`);
  process.exit(2);
}

const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const policy = loadPolicy(policyPath);
const maxSteps = Math.ceil(288000 / DECISION_MS);
const rows = [];
for (let v = 0; v < variantCount; v += 1) {
  if (only >= 0 && v !== only) continue;
  const [slot, steer] = VARIANTS[v % VARIANTS.length];
  const env = new KartSimEnv({ world, provider, seed: 1 });
  env.reset({ mode: 3, seed: 1, spawn: { kind: "start", s: 0, lane: 0, speed: 0, nitro: 0,
    instant: 0, gauge: 0, lap: 0, startWindow: true, startSlot: slot } });
  const overlay = OVERLAYS[overlayName](param);
  const state = { prev: [0, 1, 0, 0, 0] };
  let steps = 0;
  while (!env.finished && !env.failed && steps < maxSteps) {
    const action = policy.act(env.obs);
    if (steer && PERTURB_STEPS.includes(steps)) action[0] = steer;
    const applied = overlay(action, env, state);
    state.prev = applied;
    env.step(applied);
    steps += 1;
  }
  const info = env.info();
  rows.push({ slot, steer, finished: env.finished, finishMs: env.finished ? info.finishTimeMs : null,
    walls: info.wallTicks, boost: info.boostUses, instant: info.instantUses,
    waste: +info.gaugeWasted.toFixed(2), generated: +info.gaugeGenerated.toFixed(2) });
}
const times = rows.filter((r) => r.finished).map((r) => r.finishMs);
const scored = rows.map((r) => (r.finished ? r.finishMs : 240000));
const mean = scored.reduce((a, b) => a + b, 0) / scored.length;
console.log(JSON.stringify({ overlay: overlayName, param: param ?? null, only: only >= 0 ? only : null,
  finished: `${times.length}/${rows.length}`, meanMs: Math.round(mean),
  bestMs: times.length ? Math.min(...times) : null,
  walls: rows.reduce((a, r) => a + r.walls, 0),
  boost: +(rows.reduce((a, r) => a + r.boost, 0) / rows.length).toFixed(1),
  waste: +(rows.reduce((a, r) => a + r.waste, 0) / rows.length).toFixed(2),
  times: rows.map((r) => r.finishMs) }));
