/**
 * Headless KartSim world loader.
 *
 * Loads the real p3553 track archive, builds the native TrackWorld and a
 * native vehicle (疾影迅 #1587, 国服 standard speed, stock tuning), with no
 * renderer and no browser globals beyond the DOM stub the resources layer
 * touches at import time.
 */
import "./deterministic-math.mjs";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { Readable } from "node:stream";
import { fileURLToPath } from "node:url";
import { MIRROR, requireMirror } from "./native.mjs";

globalThis.document ??= { createElement: () => ({ relList: { supports: () => true } }) };

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const VEHICLE_CONFIG_PATH = path.join(__dirname, "..", "data", "vehicle-config-1587.json");

export const VEHICLE_ID = 1587;
export const DEFAULT_TRACK_FILE = "track_village_R01.rho";
export const DEFAULT_TRACK_ID = "village_R01";
export const DEFAULT_LAP_TARGET = 2;
export const RESOURCE_VERSION = "p3553";

async function readMirrorFile(...parts) {
  return readFile(path.join(requireMirror(), ...parts));
}

/** The cached config is the native DataPack2 param@cn.xml pipeline output. */
export async function loadVehicleConfig() {
  const cached = JSON.parse(await readFile(VEHICLE_CONFIG_PATH, "utf8"));
  return cached;
}

/**
 * Walk the single-path route from firstSection back to itself.
 * Returns section indices with the exact cumulative offset of each section.
 */
export function buildLapPath(track) {
  const sections = track.sections;
  const first = track.data.firstSection;
  const path = [];
  const seen = new Set();
  let index = first;
  let offset = 0;
  for (let guard = 0; guard < sections.length + 2; guard += 1) {
    if (seen.has(index)) break;
    seen.add(index);
    const section = sections[index];
    path.push({ index, start: offset, length: section.length, section });
    offset += section.length;
    const next = section.outgoing[0];
    if (!next) break;
    index = next.section;
  }
  return { path, lapLength: offset, firstSection: first, lastSection: track.data.lastSection };
}

/** Frame at a signed distance s from the start line, clamped into the lap. */
export function frameAtDistance(lapPath, s) {
  const { path: entries, lapLength } = lapPath;
  let d = ((s % lapLength) + lapLength) % lapLength;
  for (const entry of entries) {
    if (d <= entry.length || entry === entries[entries.length - 1]) {
      const local = Math.min(d, entry.length);
      const frames = entry.section.frames;
      // Walk the section's frame polyline by distance.
      let remaining = local;
      for (let i = 0; i + 1 < frames.length; i += 1) {
        const a = frames[i];
        const b = frames[i + 1];
        const len = Math.hypot(b.position.x - a.position.x, b.position.y - a.position.y,
          b.position.z - a.position.z);
        if (remaining <= len || i + 2 === frames.length) {
          const f = len > 1e-6 ? Math.max(0, Math.min(1, remaining / len)) : 0;
          const lerp = (p, q) => p + (q - p) * f;
          const forward = {
            x: lerp(a.forward.x, b.forward.x), y: lerp(a.forward.y, b.forward.y),
            z: lerp(a.forward.z, b.forward.z),
          };
          const flen = Math.hypot(forward.x, forward.y, forward.z) || 1;
          return {
            section: entry.index,
            localDistance: local,
            s: s,
            position: {
              x: lerp(a.position.x, b.position.x), y: lerp(a.position.y, b.position.y),
              z: lerp(a.position.z, b.position.z),
            },
            forward: { x: forward.x / flen, y: forward.y / flen, z: forward.z / flen },
            up: { x: lerp(a.up.x, b.up.x), y: lerp(a.up.y, b.up.y), z: lerp(a.up.z, b.up.z) },
          };
        }
        remaining -= len;
      }
      return { section: entry.index, localDistance: local, s, position: { ...frames[0].position },
        forward: { ...frames[0].forward }, up: { ...frames[0].up } };
    }
    d -= entry.length;
  }
  throw new Error("empty lap path");
}

export async function loadKartSimWorld(options = {}) {
  const trackFile = options.trackFile ?? DEFAULT_TRACK_FILE;
  const trackId = options.trackId ?? DEFAULT_TRACK_ID;
  const lapTarget = options.lapTarget ?? DEFAULT_LAP_TARGET;

  const resources = await import(path.join(__dirname, "native-modules.mjs"));
  const {
    parseManifest, decodeArchiveIndex, RhoReader, y9, YW, T2,
    installWorldOverrides, TrackWorld, AL,
  } = await resources.loadNativeModules();

  const manifest = parseManifest(
    JSON.parse((await readMirrorFile("__p3553/resources")).toString("utf8")), RESOURCE_VERSION);
  const indexes = await decodeArchiveIndex(Readable.toWeb(Readable.from([
    await readMirrorFile("__p3553/archive-index"),
  ])), manifest);
  const index = indexes.rho.find((entry) => entry.name === trackFile);
  if (!index) throw new Error(`missing archive index for ${trackFile}`);
  const bytes = await readMirrorFile("p3553", trackFile);
  const reader = new RhoReader({
    name: trackFile,
    size: bytes.length,
    arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    slice: (start = 0, end = bytes.length) => ({
      arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset + start, bytes.byteOffset + end),
    }),
  }, index);
  const trackEntry = reader.files.find((file) => file.path.toLowerCase() === "track.1s");
  if (!trackEntry) throw new Error(`${trackFile} has no track.1s`);
  const rawTrack = YW(y9(await reader.readRecord(trackEntry)), "time-attack");
  const trackData = { ...rawTrack, resourceVersion: RESOURCE_VERSION, trackId, lapTarget };

  installWorldOverrides(TrackWorld);
  const scene = new T2();
  const track = new TrackWorld(trackData, scene, {
    settings: { cameraFar: 250, fog: { color: 0x112233 } },
    clientWorldElements: () => [], clientWorldBounds: () => [],
  }, { object: new T2() }, { object: new T2() });

  const vehicleConfig = await loadVehicleConfig();
  const start = track.getStart();
  const lapPath = buildLapPath(track);

  function createVehicle() {
    const vehicle = new AL(vehicleConfig.tuning, vehicleConfig.dimensions);
    vehicle.resetFromRouteFrame(start);
    track.resetRouteState(vehicle, vehicle.body.position);
    vehicle.setRaceMotionLocked(false);
    return vehicle;
  }

  return {
    track, trackData, trackId, trackFile, lapTarget, lapPath, start, vehicleConfig,
    createVehicle, resourceVersion: RESOURCE_VERSION, mirror: MIRROR,
    frameAtDistance: (s) => frameAtDistance(lapPath, s),
  };
}
