/**
 * Self-labelling: the policy's own races as imitation anchors.
 *
 * Writes the observations of the policy's races (the eight perturbed-start
 * variants used for evaluation) with the keys the policy itself chose. When a
 * policy is fine-tuned on a few changed decisions (see residual-lab.mjs
 * --data), these anchors carry a margin loss that keeps every other decision
 * where it was.
 *
 * usage:
 *   KART_DECISION_MS=16 node --import ./env/register-raw.mjs --import tsx \
 *     tools/self-label.mjs <policy.json> <out.json> [variants=8] [stride=1] \
 *     [--label-policy base.json] [--zones lab1.json,lab2.json]
 */
import fs from "node:fs";
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv } from "../env/env.mjs";
import { loadPolicy } from "./policy-js.mjs";

const [policyPath, outPath] = process.argv.slice(2);
if (!policyPath || !outPath) {
  console.error("usage: self-label.mjs <policy.json> <out.json> [variants=8] [stride=1] " +
    "[--label-policy base.json] [--zones lab1.json,lab2.json]");
  process.exit(2);
}
const variantCount = Number(process.argv[4] ?? 8);
const stride = Number(process.argv[5] ?? 1);
// Optional: label with another policy's keys (the base policy while the
// rollout is driven by base + residual), with override zones applied to the
// labels. That makes the file an anchor set for the states the combined
// policy actually visits.
const labelIndex = process.argv.indexOf("--label-policy");
const labelPath = labelIndex >= 0 ? process.argv[labelIndex + 1] : null;
const zonesIndex = process.argv.indexOf("--zones");
const zoneFiles = zonesIndex >= 0 ? process.argv[zonesIndex + 1].split(",") : [];
const VARIANTS = [[0, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2], [0, 0], [1, 0]];
const PERTURB_STEPS = (process.env.KART_PERTURB_STEPS ?? "3,4").split(",").map(Number);

const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const policy = loadPolicy(policyPath);
const labelPolicy = labelPath ? loadPolicy(labelPath) : policy;
const HEAD_NAMES = ["dir", "thr", "drift", "nitro", "inst"];
const zones = [];
for (const file of zoneFiles) {
  const lab = JSON.parse(fs.readFileSync(file, "utf8"));
  for (const z of lab.zones ?? []) {
    zones.push({ a: z.from, b: z.to, heads: z.heads.split(",").map((part) => {
      const [name, value] = part.trim().split("=");
      return [HEAD_NAMES.indexOf(name), Number(value)];
    }) });
  }
}
const maxSteps = 7000;
const data = { obs: [], actions: [], variants: variantCount, stride, lap: [], s: [] };
const LAP = provider.lapLength;
for (let v = 0; v < variantCount; v += 1) {
  const [slot, steer] = VARIANTS[v % VARIANTS.length];
  const env = new KartSimEnv({ world, provider, seed: 1 });
  env.reset({ mode: 3, seed: 1, spawn: { kind: "start", s: 0, lane: 0, speed: 0, nitro: 0,
    instant: 0, gauge: 0, lap: 0, startWindow: true, startSlot: slot } });
  let steps = 0;
  while (!env.finished && !env.failed && steps < maxSteps) {
    const action = policy.act(env.obs);
    if (steps % stride === 0) {
      const route = world.track.getRouteState(env.vehicle);
      const here = route.distance - Math.max(0, route.lap - 1) * LAP;
      const label = labelPolicy.act(env.obs);
      for (const z of zones) {
        if (here >= z.a && here < z.b) for (const [head, value] of z.heads) label[head] = value;
      }
      data.obs.push(Array.from(env.obs, (x) => Math.fround(x)));
      data.actions.push(label);
      data.lap.push(route.lap);
      data.s.push(here);
    }
    if (steer && PERTURB_STEPS.includes(steps)) action[0] = steer;
    env.step(action);
    steps += 1;
  }
  console.log(`[self-label] variant ${v}: ${steps} steps, finished ${env.finished}`);
}
fs.writeFileSync(outPath, JSON.stringify({ data }));
console.log(`[self-label] wrote ${outPath} (${data.obs.length} samples)`);
