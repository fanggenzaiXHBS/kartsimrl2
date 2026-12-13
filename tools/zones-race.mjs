/**
 * Full-race check of a residual-lab result: the eight perturbed-start variants
 * driven by the policy with the result's override zones applied.
 *
 * The lab scores a zone by the time to a checkpoint a short distance past the
 * segment. That is not the same as being faster over a race: these policies
 * are brittle, and a zone that gains a few hundredths in its segment can send
 * the kart into a wall a few hundred metres later. Every zone has to pass
 * this check (slot 0 must not get slower, and no variant may hit a wall)
 * before it is worth training a residual for.
 *
 * usage: KART_DECISION_MS=16 node --import ./env/register-raw.mjs --import tsx \
 *   tools/zones-race.mjs <policy.json> <lab-result.json>
 */
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv } from "../env/env.mjs";
import { loadPolicy } from "./policy-js.mjs";
import fs from "node:fs";
const [policyPath, labPath, variantArg] = process.argv.slice(2);
const VARIANTS = [[0, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2], [0, 0], [1, 0]];
const PERTURB_STEPS = (process.env.KART_PERTURB_STEPS ?? "3,4").split(",").map(Number);
const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const policy = loadPolicy(policyPath);
const LAP = provider.lapLength;
const lab = JSON.parse(fs.readFileSync(labPath, "utf8"));
const names = ["dir", "thr", "drift", "nitro", "inst"];
const zones = (lab.zones ?? []).map((z) => ({ a: z.from, b: z.to,
  heads: z.heads.split(",").map((p) => { const [n, v] = p.trim().split("="); return [names.indexOf(n), Number(v)]; }) }));
const rows = [];
for (let v = 0; v < 8; v += 1) {
  const [slot, steer] = VARIANTS[v];
  const env = new KartSimEnv({ world, provider, seed: 1 });
  env.reset({ mode: 3, seed: 1, spawn: { kind: "start", s: 0, lane: 0, speed: 0, nitro: 0,
    instant: 0, gauge: 0, lap: 0, startWindow: true, startSlot: slot } });
  let steps = 0;
  const marks = [];
  while (!env.finished && !env.failed && steps < 7000) {
    const action = policy.act(env.obs);
    const rs = world.track.getRouteState(env.vehicle);
    const s = rs.distance - Math.max(0, rs.lap - 1) * LAP;
    for (const z of zones) if (s >= z.a && s < z.b) for (const [h, val] of z.heads) action[h] = val;
    if (steer && PERTURB_STEPS.includes(steps)) action[0] = steer;
    env.step(action);
    steps += 1;
    if (v === 0 && steps % 500 === 0) marks.push(`${(env.nowMs / 1000).toFixed(1)}s@${rs.lap}:${s.toFixed(0)}`);
  }
  rows.push({ v, finish: env.finished ? env.finishTimeMs : null, walls: env.totalWallTicks });
  if (v === 0) console.log("variant 0 marks:", marks.join(" "));
}
const times = rows.map((r) => r.finish);
console.log(JSON.stringify({ zones: lab.zones, times, walls: rows.map((r) => r.walls),
  mean: times.every((t) => t !== null) ? Math.round(times.reduce((a, b) => a + b, 0) / 8) : null }));
