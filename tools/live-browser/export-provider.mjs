/**
 * Export the one-lap track provider sample grid used by the 88-dim observation.
 *
 * usage (from the repository root):
 *   node --import ./env/register-raw.mjs --import tsx \
 *     tools/live-browser/export-provider.mjs /tmp/kartsim_provider.json
 */
import fs from "node:fs";
import { loadKartSimWorld } from "../../env/world.mjs";
import { buildTrackProvider } from "../../env/provider.mjs";

const outputPath = process.argv[2] ?? "/tmp/kartsim_provider.json";
const world = await loadKartSimWorld({
  trackFile: process.env.KART_TRACK_FILE || undefined,
  trackId: process.env.KART_TRACK_ID || undefined,
  lapTarget: process.env.KART_LAP_TARGET
    ? Math.max(1, Number(process.env.KART_LAP_TARGET)) : undefined,
});
const provider = buildTrackProvider(world.track, world.lapPath);
const count = provider.count;
const uniform = provider.lapLength / count;
const arrays = {
  position: [],
  forward: [],
  up: [],
  right: [],
  leftWidth: [],
  rightWidth: [],
  surface: [],
  slope: [],
  curvature: [],
};
for (let i = 0; i < count; i += 1) {
  const sample = provider.sample(i * uniform);
  arrays.position.push(sample.position.x, sample.position.y, sample.position.z);
  arrays.forward.push(sample.forward.x, sample.forward.y, sample.forward.z);
  arrays.up.push(sample.up.x, sample.up.y, sample.up.z);
  arrays.right.push(sample.right.x, sample.right.y, sample.right.z);
  arrays.leftWidth.push(sample.leftWidth);
  arrays.rightWidth.push(sample.rightWidth);
  arrays.surface.push(sample.surface);
  arrays.slope.push(sample.slope);
  arrays.curvature.push(sample.curvature);
}
const payload = { lapLength: provider.lapLength, count, uniform, step: provider.step, arrays };
fs.writeFileSync(outputPath, JSON.stringify(payload));
console.log(JSON.stringify({
  output: outputPath,
  lapLength: provider.lapLength,
  count,
  uniform,
  step: provider.step,
}));
