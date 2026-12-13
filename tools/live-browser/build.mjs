/**
 * Build the browser page script from the policy/provider JSON exports.
 *
 * usage (from the repository root):
 *   node tools/live-browser/build.mjs \
 *     tools/live-browser/policy-page.template.js \
 *     /tmp/kartsim_policy.json /tmp/kartsim_provider.json /tmp/kartsim_live_policy.js
 */
import fs from "node:fs";

const [templatePath, policyPath, providerPath, outputPath] = process.argv.slice(2);
if (!templatePath || !policyPath || !providerPath || !outputPath) {
  console.error("usage: build.mjs <template.js> <policy.json> <provider.json> <out.js>");
  process.exit(2);
}
let script = fs.readFileSync(templatePath, "utf8");
const policy = fs.readFileSync(policyPath, "utf8").trim();
const provider = fs.readFileSync(providerPath, "utf8").trim();
if (!script.includes("__POLICY__") || !script.includes("__PROVIDER__")) {
  console.error("template is missing __POLICY__ or __PROVIDER__");
  process.exit(2);
}
const decisionMs = Number(process.env.KART_DECISION_MS ?? 32);
if (!Number.isInteger(decisionMs) || decisionMs <= 0 || decisionMs % 4 !== 0) {
  console.error(`KART_DECISION_MS must be a positive multiple of 4; got ${process.env.KART_DECISION_MS}`);
  process.exit(2);
}
if (script.includes("__DECISION_MS__")) {
  script = script.replace("__DECISION_MS__", String(decisionMs));
}
// The lap target is part of the observation (lap/lap_target, race progress,
// final-lap flag); open beach courses use 1, village uses 2.
const lapTarget = Math.max(1, Number(process.env.KART_LAP_TARGET ?? 2) || 2);
if (script.includes("__LAP_TARGET__")) {
  script = script.replace(/__LAP_TARGET__/g, String(lapTarget));
}
// The deterministic template inlines the same portable Math.exp/atan2 that
// env/world.mjs installs, so browser and headless physics agree bit-for-bit.
if (script.includes("__DETERMINISTIC_MATH__")) {
  const mathPath = new URL("../../env/deterministic-math.mjs", import.meta.url);
  const math = fs.readFileSync(mathPath, "utf8").replace(/^export /gm, "");
  script = script.replace("__DETERMINISTIC_MATH__", math);
}
script = script.replace("__POLICY__", policy).replace("__PROVIDER__", provider);
fs.writeFileSync(outputPath, script);
console.log(JSON.stringify({ output: outputPath, bytes: Buffer.byteLength(script), decisionMs }));
