/**
 * Exact snapshot / restore of a headless KartSimEnv.
 *
 * Search tools (the bend lab, planners) evaluate many action sequences from
 * the same state. Re-simulating from the start for every candidate costs up
 * to a full race; a snapshot makes a candidate cost only its own segment.
 *
 * The vehicle, the input accumulator, the animation slot machine, the
 * observation builder, the kart's route state and the environment's own
 * bookkeeping are plain JavaScript object graphs, so they are cloned and
 * written back in place. Writing back in place (instead of swapping the roots)
 * keeps every reference other code holds to the vehicle and its sub-objects
 * valid. Three kinds of values get special treatment:
 *
 * - functions and primitives are leaves, copied by reference;
 * - the world, the track and the provider are shared by reference (they are
 *   not part of the kart's state) and never written;
 * - frozen objects and non-configurable class fields cannot be written, so
 *   they are compared, and a difference is reported rather than accepted.
 *
 * `snap.rev` maps every snapshot object to the live object it was cloned
 * from, so shared references (Set members, Map keys) stay the same objects
 * after a restore.
 */

const isTyped = (x) => ArrayBuffer.isView(x) && !(x instanceof DataView);
// Leaves are copied by reference: primitives and functions (a method is part
// of the code, never part of the state).
const isLeaf = (x) => x === null || typeof x !== "object";
const isShared = (x) => x instanceof WeakMap || x instanceof WeakSet || x instanceof WeakRef ||
  x instanceof Promise || (typeof FinalizationRegistry === "function" &&
    x instanceof FinalizationRegistry);

function copyTyped(x) {
  const out = new x.constructor(x.length);
  out.set(x);
  return out;
}

/**
 * Define an own data property. Plain assignment is not enough: a class can
 * declare a read-only accessor (e.g. `length`) on its prototype that an own
 * data property of the same name has to shadow.
 */
function put(target, key, value, enumerable = true) {
  Object.defineProperty(target, key, { value, writable: true, enumerable, configurable: true });
}

/** Structural equality of two object graphs (used for unwritable values). */
function deepEqual(a, b, seen = new Set()) {
  if (Object.is(a, b)) return true;
  if (isLeaf(a) || isLeaf(b)) return false;
  if (isTyped(a) || isTyped(b)) {
    if (!isTyped(a) || !isTyped(b) || a.constructor !== b.constructor || a.length !== b.length) {
      return false;
    }
    for (let i = 0; i < a.length; i += 1) if (!Object.is(a[i], b[i])) return false;
    return true;
  }
  if (a instanceof Map && b instanceof Map) {
    if (a.size !== b.size) return false;
    for (const [k, v] of a) {
      if (!b.has(k) || !deepEqual(v, b.get(k), seen)) return false;
    }
    return true;
  }
  if (a instanceof Set && b instanceof Set) {
    if (a.size !== b.size) return false;
    for (const v of a) if (!b.has(v)) return false;
    return true;
  }
  if (isShared(a) || isShared(b)) return a === b;
  if (Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;
  if (seen.has(a)) return true;
  seen.add(a);
  const ka = Reflect.ownKeys(a);
  const kb = Reflect.ownKeys(b);
  if (ka.length !== kb.length) return false;
  for (const key of ka) {
    if (!Object.prototype.hasOwnProperty.call(b, key)) return false;
    const da = Object.getOwnPropertyDescriptor(a, key);
    const db = Object.getOwnPropertyDescriptor(b, key);
    if (da.get || db.get || da.set || db.set) continue;
    if (!deepEqual(da.value, db.value, seen)) return false;
  }
  return true;
}

/**
 * Deep clone that keeps prototypes, property descriptors and aliasing.
 * `memo` maps live objects to their clones; `stop` holds objects that are
 * shared by reference (the world, the track, the provider).
 */
export function cloneGraph(root, memo = new Map(), stop = null) {
  if (isLeaf(root) || isShared(root)) return root;
  if (stop && stop.has(root)) return root;
  if (memo.has(root)) return memo.get(root);
  let out;
  if (isTyped(root)) {
    out = copyTyped(root);
    memo.set(root, out);
  } else if (root instanceof ArrayBuffer) {
    out = root.slice(0);
    memo.set(root, out);
  } else if (root instanceof Map) {
    out = new Map();
    memo.set(root, out);
    for (const [k, v] of root) out.set(cloneGraph(k, memo, stop), cloneGraph(v, memo, stop));
  } else if (root instanceof Set) {
    out = new Set();
    memo.set(root, out);
    for (const v of root) out.add(cloneGraph(v, memo, stop));
  } else if (Array.isArray(root)) {
    out = new Array(root.length);
    memo.set(root, out);
    for (const key of Reflect.ownKeys(root)) {
      if (key === "length") continue;
      const d = Object.getOwnPropertyDescriptor(root, key);
      if (d.get || d.set) continue;
      put(out, key, cloneGraph(d.value, memo, stop), d.enumerable);
    }
  } else {
    out = Object.create(Object.getPrototypeOf(root));
    memo.set(root, out);
    for (const key of Reflect.ownKeys(root)) {
      const d = Object.getOwnPropertyDescriptor(root, key);
      if (d.get || d.set) {
        Object.defineProperty(out, key, d);
        continue;
      }
      put(out, key, cloneGraph(d.value, memo, stop), d.enumerable);
    }
  }
  return out;
}

const sameShape = (live, snap) => live !== null && typeof live === "object" &&
  !isTyped(live) && !(live instanceof ArrayBuffer) &&
  Object.getPrototypeOf(live) === Object.getPrototypeOf(snap);

/** The live object a snapshot value belongs to. */
function resolve(value, memo, rev) {
  if (isLeaf(value) || isShared(value)) return value;
  if (memo.has(value)) return memo.get(value);
  if (rev && rev.has(value)) return rev.get(value);
  return cloneGraph(value);
}

/**
 * Write `snap` into `live` in place. `memo` maps snapshot objects to the live
 * objects they belong to, so shared references stay shared; `rev` is the
 * snapshot's complete snapshot-to-live map (see the module comment).
 */
export function applyGraph(live, snap, memo = new Map(), rev = null) {
  if (isLeaf(snap) || isShared(snap)) return;
  if (memo.has(snap)) return;
  if (live === null || typeof live !== "object" ||
      Object.getPrototypeOf(live) !== Object.getPrototypeOf(snap)) {
    throw new Error("snapshot shape mismatch");
  }
  memo.set(snap, live);
  if (isTyped(snap)) {
    if (live.constructor !== snap.constructor || live.length !== snap.length) {
      throw new Error("snapshot typed array mismatch");
    }
    live.set(snap);
    return;
  }
  if (snap instanceof ArrayBuffer) throw new Error("snapshot ArrayBuffer mismatch");
  if (Object.isFrozen(live)) {
    if (!deepEqual(live, snap)) throw new Error("frozen state changed since the snapshot");
    return;
  }
  if (snap instanceof Map) {
    live.clear();
    for (const [k, v] of snap) live.set(resolve(k, memo, rev), resolve(v, memo, rev));
    return;
  }
  if (snap instanceof Set) {
    live.clear();
    for (const v of snap) live.add(resolve(v, memo, rev));
    return;
  }
  const isArray = Array.isArray(snap);
  for (const key of Reflect.ownKeys(snap)) {
    if (isArray && key === "length") continue;
    const d = Object.getOwnPropertyDescriptor(snap, key);
    if (d.get || d.set) continue;
    const sv = d.value;
    const lv = live[key];
    if (sv === lv) {
      // Shared by reference (a stop object, or a leaf): nothing to write.
      memo.set(sv, lv);
      continue;
    }
    const ld = Object.getOwnPropertyDescriptor(live, key);
    if (ld && !ld.configurable) {
      // Readonly class fields are defined non-configurable and non-writable:
      // they can only be checked, or written through when they hold an object.
      if (ld.get || ld.set) continue;
      if (isLeaf(sv)) {
        if (!Object.is(ld.value, sv)) {
          throw new Error(`non-configurable property ${String(key)} changed since the snapshot`);
        }
        continue;
      }
      if (memo.has(sv)) continue;
      if (sameShape(ld.value, sv) && !Object.isFrozen(ld.value)) {
        applyGraph(ld.value, sv, memo, rev);
      } else if (!deepEqual(ld.value, sv)) {
        throw new Error(`non-configurable property ${String(key)} changed since the snapshot`);
      }
      continue;
    }
    if (isLeaf(sv) || isShared(sv)) {
      put(live, key, sv, d.enumerable);
      continue;
    }
    if (memo.has(sv)) {
      put(live, key, memo.get(sv), d.enumerable);
      continue;
    }
    if (isTyped(sv)) {
      if (isTyped(lv) && lv.constructor === sv.constructor && lv.length === sv.length) {
        lv.set(sv);
        memo.set(sv, lv);
      } else {
        put(live, key, copyTyped(sv), d.enumerable);
      }
      continue;
    }
    if (sv instanceof ArrayBuffer) {
      put(live, key, sv.slice(0), d.enumerable);
      continue;
    }
    if (sameShape(lv, sv) && !Object.isFrozen(lv)) {
      applyGraph(lv, sv, memo, rev);
    } else if (sameShape(lv, sv)) {
      if (!deepEqual(lv, sv)) throw new Error("frozen state changed since the snapshot");
    } else {
      put(live, key, cloneGraph(sv), d.enumerable);
    }
  }
  if (isArray) {
    live.length = snap.length;
  } else {
    for (const key of Reflect.ownKeys(live)) {
      if (Object.prototype.hasOwnProperty.call(snap, key)) continue;
      const ld = Object.getOwnPropertyDescriptor(live, key);
      if (ld && ld.configurable) delete live[key];
    }
  }
}

const ENV_ROOTS = ["world", "provider", "vehicle", "input", "kartAnimation", "obsBuilder", "rng"];

export function snapshotEnv(env) {
  const memo = new Map();
  const track = env.world.track;
  const stop = new Set([env.world, env.provider, track]);
  const fields = {};
  for (const key of Object.keys(env)) {
    if (!ENV_ROOTS.includes(key)) fields[key] = env[key];
  }
  const snap = {
    vehicle: cloneGraph(env.vehicle, memo, stop),
    input: cloneGraph(env.input, memo, stop),
    kartAnimation: cloneGraph(env.kartAnimation, memo, stop),
    obsBuilder: cloneGraph(env.obsBuilder, memo, stop),
    routeState: cloneGraph(track.routeStates.get(env.vehicle), memo, stop),
    fields: cloneGraph(fields, memo, stop),
  };
  snap.rev = new Map();
  for (const [live, copy] of memo) snap.rev.set(copy, live);
  return snap;
}

export function restoreEnv(env, snap) {
  const memo = new Map();
  const rev = snap.rev;
  const track = env.world.track;
  applyGraph(env.vehicle, snap.vehicle, memo, rev);
  applyGraph(env.input, snap.input, memo, rev);
  applyGraph(env.kartAnimation, snap.kartAnimation, memo, rev);
  applyGraph(env.obsBuilder, snap.obsBuilder, memo, rev);
  applyGraph(track.routeStates.get(env.vehicle), snap.routeState, memo, rev);
  for (const key of Object.keys(snap.fields)) {
    const sv = snap.fields[key];
    const lv = env[key];
    if (isLeaf(sv) || isShared(sv)) {
      env[key] = sv;
      continue;
    }
    if (isTyped(sv)) {
      if (isTyped(lv) && lv.constructor === sv.constructor && lv.length === sv.length) lv.set(sv);
      else env[key] = copyTyped(sv);
      continue;
    }
    if (sameShape(lv, sv) && !Object.isFrozen(lv)) {
      applyGraph(lv, sv, memo, rev);
    } else {
      env[key] = cloneGraph(sv);
    }
  }
  for (const key of Object.keys(env)) {
    if (!ENV_ROOTS.includes(key) && !Object.prototype.hasOwnProperty.call(snap.fields, key)) {
      delete env[key];
    }
  }
}
