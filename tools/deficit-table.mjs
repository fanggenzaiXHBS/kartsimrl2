/**
 * Where does a policy lose time? Runs the benchmark race (slot 0, no start
 * perturbation) and prints, per 100 m of route distance, the time the kart
 * spent, its speeds, and how that time split between the physics states
 * (0 no boost, 1 start booster, 2 mini-boost, 3 nitro, 10 dual; "inst" is the
 * instant boost on top). The deficit is measured against a constant reference
 * speed over the same road.
 *
 * usage: KART_DECISION_MS=16 node --import ./env/register-raw.mjs --import tsx \
 *   tools/deficit-table.mjs <policy.json> [reference-kmh=290] [out.json]
 */
import fs from "node:fs";
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
import { KartSimEnv } from "../env/env.mjs";
import { loadPolicy } from "./policy-js.mjs";

const [policyPath, refArg, outPath] = process.argv.slice(2);
if (!policyPath) {
  console.error("usage: deficit-table.mjs <policy.json> [reference-kmh=290] [out.json]");
  process.exit(2);
}
const REF_KMH = Number(refArg ?? 290);
const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const policy = loadPolicy(policyPath);
const env = new KartSimEnv({ world, provider, seed: 1 });
env.reset({ mode: 3, seed: 1, spawn: { kind: "start", s: 0, lane: 0, speed: 0, nitro: 0,
  instant: 0, gauge: 0, lap: 0, startWindow: true, startSlot: 0 } });
let steps = 0;
while (!env.finished && !env.failed && steps < 15000) {
  env.step(policy.act(env.obs));
  steps += 1;
}
const summary = env.episodeSummary();
const refMs = (metres) => metres / (REF_KMH / 3.6) * 1000;
// A compression gap is 9-110 m of road inside one route metre. The deficit is
// measured against the real road length, so a gap sector is compared with
// 100 m plus the gap's own road (chord length between its two samples).
const gaps = env.gapIntervals();
const gapExtra = gaps.map(([a, b]) => {
  let length = 0;
  let prev = provider.sample(a).position;
  for (let s = a + 0.5; s <= b + 1e-9; s += 0.5) {
    const cur = provider.sample(s).position;
    length += Math.hypot(cur.x - prev.x, cur.z - prev.z);
    prev = cur;
  }
  return { a, extra: length - (b - a) };
});
const LAP = provider.lapLength;
const raceMetres = summary.distance;
const rows = [];
for (const sector of summary.sectors) {
  const st = sector.stateMs ?? {};
  const lap = Math.min(2, Math.floor(sector.s / LAP) + 1);
  const start = sector.s - (lap - 1) * LAP;
  const local = Math.round(start);
  const metres = Math.min(100, raceMetres - sector.s);
  const extra = gapExtra.filter((g) => g.a >= start && g.a < start + 100)
    .reduce((sum, g) => sum + g.extra, 0);
  rows.push({
    s: local, lap, ms: sector.ms, metres: Math.round(metres + extra),
    deficitMs: Math.round(sector.ms - refMs(metres + extra)),
    meanKmh: sector.meanKmh, minKmh: sector.minKmh, walls: sector.walls,
    noBoostMs: st[0] ?? 0, miniMs: st[2] ?? 0, nitroMs: (st[3] ?? 0) + (st[1] ?? 0),
    dualMs: st[10] ?? 0, gap: extra > 0,
  });
}
const total = rows.reduce((a, r) => a + r.deficitMs, 0);
const realMetres = rows.reduce((a, r) => a + r.metres, 0);
console.log(`${policyPath}: finish ${summary.finishMs} ms, walls ${summary.wallTicks}, ` +
  `boost uses ${summary.boostUses}, minis ${summary.minis}, gauge wasted ${summary.gaugeWasted} slots`);
console.log(`road ${realMetres} m; at a constant ${REF_KMH} km/h that is ${Math.round(refMs(realMetres))} ms; ` +
  `deficit ${total} ms (${(realMetres / (summary.finishMs / 1000) * 3.6).toFixed(1)} km/h average over the real road)`);
console.log("lap    s    ms  deficit  mean  min  | noBoost  mini  nitro   dual  walls  note");
for (const r of rows) {
  console.log(`${String(r.lap).padStart(3)} ${String(r.s).padStart(5)} ${String(r.ms).padStart(5)} ${String(r.deficitMs).padStart(7)} ${String(r.meanKmh).padStart(5)} ${String(r.minKmh).padStart(4)}  | ${String(r.noBoostMs).padStart(7)} ${String(r.miniMs).padStart(5)} ${String(r.nitroMs).padStart(6)} ${String(r.dualMs).padStart(6)} ${String(r.walls).padStart(5)}  ${r.gap ? "route gap" : ""}`);
}
// Worst sectors by deficit, per lap.
for (const lap of [1, 2]) {
  const worst = rows.filter((r) => r.lap === lap && r.deficitMs > 0).sort((a, b) => b.deficitMs - a.deficitMs).slice(0, 8);
  console.log(`lap ${lap} worst sectors:`, worst.map((r) => `s${r.s} +${r.deficitMs}ms (${r.meanKmh} km/h)`).join(", "));
}
if (outPath) fs.writeFileSync(outPath, JSON.stringify({ policy: policyPath, referenceKmh: REF_KMH, summary, rows }, null, 1));
