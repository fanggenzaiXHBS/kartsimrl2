/**
 * Gate 1: deterministic replay + standard .ksv export + native decode.
 * The decision interval comes from KART_DECISION_MS (default 32 ms).
 *
 * usage: node --import ./env/register-raw.mjs --import tsx tools/gate1.mjs <actions.json> <out.ksv>
 */
import fs from "node:fs";
import path from "node:path";
import { buildKsv, validateKsv, LEAD_IN_MS } from "./export-ksv.mjs";

const inputPath = process.argv[2];
const outputPath = process.argv[3] ?? "data/gate1/replay.ksv";
if (!inputPath) {
  console.error("usage: gate1.mjs <actions.json> <out.ksv>");
  process.exit(2);
}
const log = JSON.parse(fs.readFileSync(inputPath, "utf8"));

console.log("[gate1] replay #1");
const first = await buildKsv(log);
console.log("[gate1] replay #2");
const second = await buildKsv(log);

const poseKey = (pose) => [pose.x, pose.y, pose.z, pose.w, pose.qx, pose.qy, pose.qz, pose.status,
  pose.timeMs];
let firstMismatch = null;
const length = Math.min(first.sampledPoses.length, second.sampledPoses.length);
for (let i = 0; i < length; i += 1) {
  const a = poseKey(first.sampledPoses[i]);
  const b = poseKey(second.sampledPoses[i]);
  if (a.some((value, k) => value !== b[k])) { firstMismatch = i; break; }
}
const posesEqual = firstMismatch === null && first.sampledPoses.length === second.sampledPoses.length;
const byteEqual = Buffer.compare(Buffer.from(first.bytes), Buffer.from(second.bytes)) === 0;

fs.mkdirSync(path.dirname(path.resolve(outputPath)), { recursive: true });
fs.writeFileSync(outputPath, first.bytes);
const validation = validateKsv(first.bytes, first.header, first.stamps,
  first.sampledPoses, first.world.track, log.lapTarget ?? 2, LEAD_IN_MS);

const criteria = {
  deterministicPoses: posesEqual,
  deterministicBytes: byteEqual,
  nativeDecode: validation.decodeOk === true,
  frameCountPositive: validation.frameCount > 0,
  replayFinished: first.env.finished === true,
  headerTimeMatchesReplay: Math.abs(validation.routeCrossingDeltaMs ?? 1e9) <= 100,
  positionErrorWithin1m: validation.maxQuantizedPosError <= 1.0,
};
const passed = Object.values(criteria).every(Boolean);
const report = {
  passed, criteria, input: path.basename(inputPath), output: path.basename(outputPath),
  actionSteps: log.actions.length, finishTimeMs: first.elapsed,
  finished: first.env.finished, failReason: first.env.failReason || null,
  byteLength: first.bytes.length, sampledPoses: first.sampledPoses.length,
  validation, firstMismatch, generatedAt: new Date().toISOString(),
};
fs.writeFileSync(outputPath.replace(/\.ksv$/i, ".gate1.json"), JSON.stringify(report, null, 1));
console.log(JSON.stringify(report, null, 1));
process.exit(passed ? 0 : 1);
