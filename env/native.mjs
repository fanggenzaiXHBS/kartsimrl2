/**
 * Locations of the native KartSim checkout used by the RL pipeline.
 *
 * The native checkout is never modified. `mirror` is linked into this
 * repository (see ./link-native.sh) and the native TypeScript is imported by
 * absolute path, so every relative import inside the game keeps resolving
 * inside the game.
 */
import { execFileSync } from "node:child_process";
import { existsSync, realpathSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const RL_ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
export const NATIVE_ROOT = path.resolve(process.env.KARTSIM_NATIVE ?? path.join(RL_ROOT, "..", "KartSim"));
export const NATIVE_SRC = path.join(NATIVE_ROOT, "client", "src");
export const MIRROR = path.join(RL_ROOT, "mirror");

export function requireMirror() {
  if (!existsSync(MIRROR)) {
    throw new Error(`native resources missing: ${MIRROR}. Run ./link-native.sh (KARTSIM_NATIVE=... if needed).`);
  }
  return MIRROR;
}

export function nativeGitProvenance() {
  try {
    const root = realpathSync(NATIVE_ROOT);
    const commit = execFileSync("git", ["-C", root, "rev-parse", "HEAD"], { encoding: "utf8" }).trim();
    const dirty = execFileSync("git", ["-C", root, "status", "--porcelain"], { encoding: "utf8" }).trim().length > 0;
    return { root, commit, dirty };
  } catch (error) {
    return { root: NATIVE_ROOT, commit: null, dirty: null, note: String(error?.message ?? error) };
  }
}

/** Dynamic import of a native TypeScript module by path under client/src. */
export function nativeImport(relativePath) {
  return import(path.join(NATIVE_SRC, relativePath));
}
