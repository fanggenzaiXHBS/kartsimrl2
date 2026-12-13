/** Dump a .ksv ghost + track geometry as JSON for the offline video renderer. */
import fs from "node:fs";
import path from "node:path";
import { NATIVE_SRC } from "../env/native.mjs";
import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";

const ksvPath = process.argv[2] ?? "exports/best_s2_01m51s48.ksv";
const outPath = process.argv[3] ?? "/tmp/replay.json";
const { decodeKsvFile } = await import(path.join(NATIVE_SRC, "game/ghost/ksv-codec.ts"));
const { ksvCompression } = await import(path.join(NATIVE_SRC, "codecs/ksv-compression.ts"));
const world = await loadKartSimWorld();
const provider = buildTrackProvider(world.track, world.lapPath);
const recording = decodeKsvFile(new Uint8Array(fs.readFileSync(ksvPath)), 1500, ksvCompression);
const raw = recording.records[0].stamps;
const G6 = 6, WD = 590, VD = 50;
const frames = raw.map((f) => ({
  t: f.time * 100,
  x: f.x / G6,
  z: -f.y / G6,
  y: f.z / VD + WD,
  status: f.status,
  drift: (f.status & 128) !== 0,
  instant: (f.status & 32768) !== 0,
  dual: (f.status & 8192) !== 0,
}));
// Track samples for the map (2 m).
const step = 2;
const count = Math.floor(provider.lapLength / step);
const samples = [];
for (let i = 0; i < count; i += 1) {
  const s = i * step;
  const c = provider.sample(s);
  samples.push({ s, x: c.position.x, z: c.position.z, l: c.leftWidth, r: c.rightWidth,
    surf: c.surface });
}
// Unwrap progress with the nearest centreline sample.
const frameProgress = [];
let previous = 0;
let lapOffset = 0;
for (const f of frames) {
  let best = 0;
  let bestD = Infinity;
  for (let i = 0; i < samples.length; i += 1) {
    const d = (samples[i].x - f.x) ** 2 + (samples[i].z - f.z) ** 2;
    if (d < bestD) { bestD = d; best = i; }
  }
  let s = samples[best].s;
  if (s < previous - provider.lapLength / 2) lapOffset += provider.lapLength;
  previous = s;
  frameProgress.push(s + lapOffset);
}
// Speed from the recorded positions (km/h), smoothed.
for (let i = 0; i < frames.length; i += 1) {
  const a = frames[Math.max(0, i - 1)];
  const b = frames[Math.min(frames.length - 1, i + 1)];
  const dt = Math.max(0.001, (b.t - a.t) / 1000);
  frames[i].speed = (Math.hypot(b.x - a.x, b.z - a.z) / dt) * 3.6;
  frames[i].progress = frameProgress[i];
}
const meta = {
  trackId: recording.trackName,
  bestTimeMs: recording.bestTimeMs,
  player: recording.players[0]?.playerName ?? "",
  kart: recording.players[0]?.equipment?.kart ?? 0,
  lapLength: provider.lapLength,
  lapTarget: world.lapTarget,
  durationMs: frames.at(-1)?.t ?? 0,
  leadInMs: 7000,
  startX: frames[0]?.x, startZ: frames[0]?.z,
};
fs.writeFileSync(outPath, JSON.stringify({ meta, samples, frames }));
console.log(JSON.stringify({ out: outPath, frames: frames.length, samples: samples.length,
  durationMs: meta.durationMs, bestTimeMs: meta.bestTimeMs, lapLength: meta.lapLength }));
