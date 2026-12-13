/**
 * Replay a browser deterministic-run trace through the headless env and
 * compare every decision-boundary state bit-for-bit.
 *
 * usage: KART_DECISION_MS=16 node --import ./env/register-raw.mjs --import tsx \
 *   tools/parity-replay.mjs <det-run.json>
 *
 * <det-run.json> is JSON.stringify({ actionLog, trace, finishMs, crashCount })
 * from window.__detRun after a deterministic browser race.
 *
 * Comparison fields: x/y/z, display speed, localForward/localRight,
 * physicsState, nitro, instantGauge, animationSlot. The trace's last entry may
 * be the finish state (finish: true); it is compared after the last action.
 */
import fs from "node:fs";
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv, DECISION_MS } from "../env/env.mjs";

const inputPath = process.argv[2];
if (!inputPath) {
  console.error("usage: parity-replay.mjs <det-run.json>");
  process.exit(2);
}
const det = JSON.parse(fs.readFileSync(inputPath, "utf8"));
const actions = det.actionLog ?? [];
const trace = det.trace ?? [];
if (!actions.length || !trace.length) {
  console.error("parity-replay: missing actionLog or trace");
  process.exit(2);
}

const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const env = new KartSimEnv({ world, provider, seed: 1 });
env.rewardGaugeBonus = false;
env.reset({ mode: 1 });

const capture = () => ({
  x: env.vehicle.body.position.x,
  y: env.vehicle.body.position.y,
  z: env.vehicle.body.position.z,
  speed: env.vehicle.displaySpeedKmh(),
  localForward: env.vehicle.runtime.localForwardSpeed,
  localRight: env.vehicle.runtime.localRightSpeed,
  physicsState: env.vehicle.runtime.physicsState,
  nitro: env.vehicle.state.nitro,
  instantGauge: env.vehicle.runtime.instantGauge,
  animationSlot: env.vehicle.runtime.animationSlot,
});
const FIELDS = Object.keys(capture());
const compare = (headless, browser, index) => {
  for (const field of FIELDS) {
    const a = headless[field];
    const b = browser[field];
    if (a !== b) {
      return { index, field, headless: a, browser: b,
        t: browser.t ?? null, finish: !!browser.finish };
    }
  }
  return null;
};

let firstDiff = null;
const initial = compare(capture(), trace[0], 0);
if (initial) firstDiff = initial;
let steps = 0;
for (let i = 0; i < actions.length && !firstDiff; i += 1) {
  env.step(actions[i]);
  steps += 1;
  const expected = trace[steps];
  if (expected) {
    const diff = compare(capture(), expected, steps);
    if (diff) firstDiff = diff;
  }
  if (env.finished || env.failed) {
    if (!expected?.finish) {
      firstDiff = firstDiff ?? {
        index: steps, field: "unexpected-termination",
        headless: { finished: env.finished, failed: env.failed,
          failReason: env.failReason, finishTimeMs: env.finishTimeMs },
        browser: { finish: !!expected?.finish, t: expected?.t ?? null },
      };
    }
    break;
  }
}
const final = capture();
const result = {
  decisionMs: DECISION_MS,
  browserMs: det.finishMs ?? null,
  browserTrace: trace.length,
  browserActions: actions.length,
  steps,
  firstDiff,
  counts: {
    headless: {
      finished: env.finished, failed: env.failed, failReason: env.failReason,
      finishTimeMs: env.finishTimeMs,
      crash: env.vehicle.runtime.resultCrashCount,
      booster: env.vehicle.runtime.resultBoosterCount,
      wallTicks: env.totalWallTicks,
    },
    browser: det.crashCount ?? null,
  },
  final,
  passed: firstDiff === null,
};
console.log(JSON.stringify(result, null, 1));
process.exit(firstDiff === null ? 0 : 1);
