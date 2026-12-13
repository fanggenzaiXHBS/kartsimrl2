/**
 * Track geometry provider: one lap of the native route sampled every metre.
 *
 * Positions use the client coordinate system (y up), exactly like the native
 * RouteSection frames. The vehicle body uses the physics frame
 * (x, y=-z_client, z=y_client); conversion helpers live here.
 */
export const SURFACE_ROAD = 0;
export const SURFACE_DIRT = 1;
export const SURFACE_SLIP = 2;
export const SURFACE_RAIL = 3;
export const SURFACE_OTHER = 4;
export const SURFACE_NAMES = ["road", "dirt", "slip", "rail", "other"];

const f32 = Math.fround;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function unit(v) {
  const length = Math.hypot(v.x, v.y, v.z) || 1;
  return { x: v.x / length, y: v.y / length, z: v.z / length };
}
function cross(a, b) {
  return {
    x: f32(f32(a.y * b.z) - f32(a.z * b.y)),
    y: f32(f32(a.z * b.x) - f32(a.x * b.z)),
    z: f32(f32(a.x * b.y) - f32(a.y * b.x)),
  };
}

export function bodyToClient(v) {
  return { x: v.x, y: v.z, z: -v.y };
}
export function clientToBody(v) {
  return { x: v.x, y: -v.z, z: v.y };
}

export function classifyRoadDescriptor(descriptor) {
  if (!descriptor || !descriptor.road) return SURFACE_OTHER;
  const attributes = descriptor.road.attributes ?? [];
  const surface = attributes.find((attribute) => attribute.name === "surface")?.value;
  if (surface === "dirt") return SURFACE_DIRT;
  if (surface === "slip") return SURFACE_SLIP;
  if (attributes.some((attribute) => attribute.name === "rail" && attribute.value)) return SURFACE_RAIL;
  return SURFACE_ROAD;
}

export function classifySurfaceString(value) {
  switch (value) {
    case "dirt": return SURFACE_DIRT;
    case "slip": return SURFACE_SLIP;
    case "rail": return SURFACE_RAIL;
    case "road": case "": case undefined: case null: return SURFACE_ROAD;
    default: return SURFACE_OTHER;
  }
}

function frameAtLocal(section, localDistance) {
  const frames = section.frames;
  if (!frames.length) return null;
  let remaining = Math.max(0, localDistance);
  for (let i = 0; i + 1 < frames.length; i += 1) {
    const a = frames[i];
    const b = frames[i + 1];
    const length = Math.hypot(b.position.x - a.position.x, b.position.y - a.position.y,
      b.position.z - a.position.z);
    if (remaining <= length || i + 2 === frames.length) {
      const t = length > 1e-6 ? clamp(remaining / length, 0, 1) : 0;
      const lerp = (p, q) => p + (q - p) * t;
      return {
        position: { x: lerp(a.position.x, b.position.x), y: lerp(a.position.y, b.position.y),
          z: lerp(a.position.z, b.position.z) },
        forward: unit({ x: lerp(a.forward.x, b.forward.x), y: lerp(a.forward.y, b.forward.y),
          z: lerp(a.forward.z, b.forward.z) }),
        up: unit({ x: lerp(a.up.x, b.up.x), y: lerp(a.up.y, b.up.y), z: lerp(a.up.z, b.up.z) }),
      };
    }
    remaining -= length;
  }
  return null;
}

/**
 * Build the provider from the native TrackWorld and its lap path.
 * @param {object} track native TrackWorld
 * @param {{path: Array<{index:number,start:number,length:number,section:object}>,
 *   lapLength:number, firstSection:number}} lapPath
 */
export function buildTrackProvider(track, lapPath, options = {}) {
  const step = options.step ?? 1;
  const maxWidth = options.maxWidth ?? 30;
  const { path: entries, lapLength } = lapPath;
  const count = Math.max(4, Math.round(lapLength / step));
  const uniform = lapLength / count;

  const position = new Float32Array(count * 3);
  const forward = new Float32Array(count * 3);
  const upv = new Float32Array(count * 3);
  const rightv = new Float32Array(count * 3);
  const leftWidth = new Float32Array(count);
  const rightWidth = new Float32Array(count);
  const surface = new Uint8Array(count);
  const slope = new Float32Array(count);
  const curvature = new Float32Array(count);

  let entryIndex = 0;
  let rawIndex = 0;
  const headings = new Float32Array(count);

  for (let i = 0; i < count; i += 1) {
    const s = i * uniform;
    while (entryIndex + 1 < entries.length && s >= entries[entryIndex].start + entries[entryIndex].length) {
      entryIndex += 1;
    }
    const entry = entries[entryIndex];
    const local = clamp(s - entry.start, 0, entry.length);
    const frame = frameAtLocal(entry.section, local);
    if (!frame) continue;
    const dir = unit(frame.forward);
    const up = unit(frame.up);
    const right = unit(cross(up, dir));
    const base = rawIndex * 3;
    position[base] = frame.position.x;
    position[base + 1] = frame.position.y;
    position[base + 2] = frame.position.z;
    forward[base] = dir.x;
    forward[base + 1] = dir.y;
    forward[base + 2] = dir.z;
    upv[base] = up.x;
    upv[base + 1] = up.y;
    upv[base + 2] = up.z;
    rightv[base] = right.x;
    rightv[base + 1] = right.y;
    rightv[base + 2] = right.z;
    slope[rawIndex] = dir.y;
    headings[rawIndex] = Math.atan2(dir.x, dir.z);

    const origin = {
      x: frame.position.x + up.x * 0.6,
      y: frame.position.y + up.y * 0.6,
      z: frame.position.z + up.z * 0.6,
    };
    const cast = (sign) => {
      const hit = track.rayQuery(origin, {
        x: right.x * maxWidth * sign, y: right.y * maxWidth * sign, z: right.z * maxWidth * sign,
      }, true);
      if (!hit || !hit.point) return 8;
      return clamp(Math.hypot(hit.point.x - origin.x, hit.point.y - origin.y,
        hit.point.z - origin.z), 0.2, maxWidth);
    };
    rightWidth[rawIndex] = cast(1);
    leftWidth[rawIndex] = cast(-1);

    let surfaceId = classifySurfaceString(entry.section.surface);
    const ground = track.rayQuery({
      x: frame.position.x + up.x, y: frame.position.y + up.y, z: frame.position.z + up.z,
    }, { x: -up.x * 4, y: -up.y * 4, z: -up.z * 4 }, false);
    if (ground?.roadDescriptor) surfaceId = classifyRoadDescriptor(ground.roadDescriptor);
    surface[rawIndex] = surfaceId;
    rawIndex += 1;
  }

  const n = rawIndex;
  for (let i = 0; i < n; i += 1) {
    const prev = headings[(i - 1 + n) % n];
    const next = headings[(i + 1) % n];
    let delta = next - prev;
    while (delta > Math.PI) delta -= Math.PI * 2;
    while (delta < -Math.PI) delta += Math.PI * 2;
    curvature[i] = delta / (2 * uniform);
  }

  const wrap = (s) => ((s % lapLength) + lapLength) % lapLength;
  function sample(s) {
    const wrapped = wrap(s);
    const pos = wrapped / uniform;
    const i = Math.floor(pos) % n;
    const j = (i + 1) % n;
    const t = pos - Math.floor(pos);
    const lerp = (array, stride, k) => array[i * stride + k] + (array[j * stride + k] - array[i * stride + k]) * t;
    return {
      s: wrapped,
      position: { x: lerp(position, 3, 0), y: lerp(position, 3, 1), z: lerp(position, 3, 2) },
      forward: unit({ x: lerp(forward, 3, 0), y: lerp(forward, 3, 1), z: lerp(forward, 3, 2) }),
      up: unit({ x: lerp(upv, 3, 0), y: lerp(upv, 3, 1), z: lerp(upv, 3, 2) }),
      right: unit({ x: lerp(rightv, 3, 0), y: lerp(rightv, 3, 1), z: lerp(rightv, 3, 2) }),
      leftWidth: lerp(leftWidth, 1, 0),
      rightWidth: lerp(rightWidth, 1, 0),
      surface: surface[i],
      slope: lerp(slope, 1, 0),
      curvature: lerp(curvature, 1, 0),
    };
  }

  return {
    lapLength, step, count: n, sample, wrap,
    /** Road surface at a point offset laterally from the centreline. */
    roadAt(s, lateralOffset = 0, drop = 4) {
      const c = sample(s);
      const origin = {
        x: c.position.x + c.right.x * lateralOffset + c.up.x * 1.5,
        y: c.position.y + c.right.y * lateralOffset + c.up.y * 1.5,
        z: c.position.z + c.right.z * lateralOffset + c.up.z * 1.5,
      };
      const hit = track.rayQuery(origin, {
        x: -c.up.x * drop, y: -c.up.y * drop, z: -c.up.z * drop,
      }, false);
      if (!hit?.roadDescriptor) return SURFACE_OTHER;
      return classifyRoadDescriptor(hit.roadDescriptor);
    },
  };
}
