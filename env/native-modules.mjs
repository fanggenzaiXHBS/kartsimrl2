/**
 * The native module surface used by the headless pipeline, in one place.
 * Every import points into the untouched KartSim checkout.
 */
import path from "node:path";
import { NATIVE_SRC } from "./native.mjs";

export async function loadNativeModules() {
  const [manifest, archiveIndex, rho, formats, vendor, world, driving, resources] = await Promise.all([
    import(path.join(NATIVE_SRC, "resources/manifest.ts")),
    import(path.join(NATIVE_SRC, "resources/archive-index.ts")),
    import(path.join(NATIVE_SRC, "codecs/rho.ts")),
    import(path.join(NATIVE_SRC, "generated/formats.js")),
    import(path.join(NATIVE_SRC, "generated/vendor.js")),
    import(path.join(NATIVE_SRC, "generated/world.js")),
    import(path.join(NATIVE_SRC, "generated/driving.js")),
    import(path.join(NATIVE_SRC, "world/install.ts")),
  ]);
  return {
    parseManifest: manifest.parseResourceManifest,
    decodeArchiveIndex: archiveIndex.decodeArchiveIndex,
    RhoReader: rho.RhoReader,
    y9: formats.y9,
    YW: formats.YW,
    T2: vendor.T2,
    installWorldOverrides: resources.installWorldOverrides,
    TrackWorld: world._L,
    AL: driving.AL,
  };
}
