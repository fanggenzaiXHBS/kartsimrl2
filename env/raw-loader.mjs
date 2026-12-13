// Async ?raw loader for the native KartSim modules (Vite's ?raw import).
// Node's synchronous registerHooks path in src/physics/node-raw-test-hook.mjs
// does not compose with tsx on this Node version; this loader does.
import { readFile } from "node:fs/promises";

export async function load(url, context, nextLoad) {
  if (url.startsWith("file:") && url.endsWith("?raw")) {
    const content = await readFile(new URL(url.slice(0, -4)), "utf8");
    return {
      format: "module",
      source: `export default ${JSON.stringify(content)};`,
      shortCircuit: true,
    };
  }
  return nextLoad(url, context);
}
