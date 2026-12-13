/**
 * Deterministic float32 actor in plain JS (no PyTorch), for headless tools.
 *
 * The checkpoint is exported with tools/live-browser/export-policy.py (actor
 * tensors + observation RunningMeanStd). The arithmetic follows the browser
 * template (tools/live-browser/policy-page.deterministic.template.js): every
 * multiply/add is rounded to float32, which reproduces the PyTorch argmax on
 * the recorded trajectories.
 */
import fs from "node:fs";

const f32 = Math.fround;

// Weights are flattened into Float32Array at load time and every intermediate
// buffer is allocated once. The arithmetic is unchanged: each multiply/add is
// still rounded to float32 in the same order, so the actions are bit-identical
// to the array-of-arrays version (verified over full races). Typed-array loads
// let V8 keep the inner loop in float32, which is what makes this fast enough
// for the search tools (the actor is ~10x the cost of the physics otherwise).
function flat(rows) {
  // LayerNorm parameters are 1-D; linear weights are [out][in].
  if (!Array.isArray(rows[0])) return Float32Array.from(rows);
  const n = rows.length;
  const m = rows[0].length;
  const out = new Float32Array(n * m);
  for (let r = 0; r < n; r += 1) {
    const row = rows[r];
    for (let c = 0; c < m; c += 1) out[r * m + c] = row[c];
  }
  return out;
}

function linearInto(out, x, w, b, inDim) {
  const outDim = b.length;
  for (let o = 0; o < outDim; o += 1) {
    const base = o * inDim;
    let sum = f32(b[o]);
    for (let i = 0; i < inDim; i += 1) sum = f32(sum + w[base + i] * x[i]);
    out[o] = sum;
  }
}

function layerNormInto(out, x, gamma, beta) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i += 1) mean = f32(mean + x[i]);
  mean = f32(mean / n);
  let variance = 0;
  for (let i = 0; i < n; i += 1) {
    const d = f32(x[i] - mean);
    variance = f32(variance + f32(d * d));
  }
  variance = f32(variance / n);
  const inv = f32(1 / Math.sqrt(f32(variance + 1e-5)));
  for (let i = 0; i < n; i += 1) {
    out[i] = f32(f32(f32(f32(x[i] - mean) * inv) * gamma[i]) + beta[i]);
  }
}

function siluInto(out, x) {
  for (let i = 0; i < x.length; i += 1) {
    const s = f32(1 / (1 + Math.exp(-x[i])));
    out[i] = f32(x[i] * s);
  }
}

export function loadPolicy(path) {
  const payload = JSON.parse(fs.readFileSync(path, "utf8"));
  const W = payload.actor;
  // Optional residual branch (python/kartrl/residual.py): a small MLP on the
  // same normalised observation whose logits are added to the actor's.
  const R = payload.residual ?? null;
  const bumpThreshold = f32(payload.residual_bump_threshold ?? 1);
  const mean = Float64Array.from(payload.rms.mean);
  const variance = Float64Array.from(payload.rms.var);
  const dim = mean.length;
  const invStd = new Float64Array(dim);
  for (let i = 0; i < dim; i += 1) invStd[i] = 1 / Math.sqrt(variance[i] + 1e-4);

  const layer = (name) => ({
    w: flat(W[`${name}.weight`]),
    b: Float32Array.from(W[`${name}.bias`]),
  });
  const l0 = layer("trunk.0");
  const ln1 = layer("trunk.1");
  const l3 = layer("trunk.3");
  const ln2 = layer("trunk.4");
  const l6 = layer("trunk.6");
  const hidden = l0.b.length;
  const heads = [0, 1, 2, 3, 4].map((h) => layer(`heads.${h}`));
  const headSizes = heads.map((h) => h.b.length);
  let headTotal = 0;
  for (const size of headSizes) headTotal += size;
  const headOffsets = [];
  for (const size of headSizes) {
    headOffsets.push(headTotal);
    headTotal += size;
  }

  const x0 = new Float32Array(dim);
  const h1 = new Float32Array(hidden);
  const h2 = new Float32Array(hidden);
  const h3 = new Float32Array(hidden);
  const feat = new Float32Array(hidden);
  const logits = new Float32Array(headTotal);
  let r1 = null;
  let r2 = null;
  let gate = null;
  const extra = new Float32Array(Math.max(...headSizes));
  if (R) {
    r1 = new Float32Array(R["net.0.bias"].length);
    r2 = new Float32Array(R["net.2.bias"].length);
    gate = new Float32Array(R["gate.bias"].length);
  }
  const action = [0, 0, 0, 0, 0];

  /** argmax action per head */
  const act = (obs) => {
    for (let i = 0; i < dim; i += 1) {
      const v = (obs[i] - mean[i]) * invStd[i];
      x0[i] = v > 5 ? 5 : v < -5 ? -5 : v;
    }
    let res = null;
    if (R) {
      linearInto(r1, x0, flatCache(R, "net.0"), Float32Array.from(R["net.0.bias"]), dim);
      siluInto(r1, r1);
      linearInto(r2, r1, flatCache(R, "net.2"), Float32Array.from(R["net.2.bias"]), r1.length);
      siluInto(r2, r2);
      linearInto(gate, r2, flatCache(R, "gate"), Float32Array.from(R["gate.bias"]), r2.length);
      res = r2;
    }
    linearInto(h1, x0, l0.w, l0.b, dim);
    layerNormInto(h2, h1, ln1.w, ln1.b);
    siluInto(h1, h2);
    linearInto(h3, h1, l3.w, l3.b, hidden);
    layerNormInto(h2, h3, ln2.w, ln2.b);
    siluInto(h1, h2);
    linearInto(feat, h1, l6.w, l6.b, hidden);
    for (let h = 0; h < 5; h += 1) {
      const size = headSizes[h];
      const offset = headOffsets[h];
      for (let k = 0; k < size; k += 1) {
        const base = k * hidden;
        let sum = f32(heads[h].b[k]);
        for (let i = 0; i < hidden; i += 1) sum = f32(sum + heads[h].w[base + i] * feat[i]);
        logits[offset + k] = sum;
      }
      if (R) {
        // combined = clamp(1 - bump, 0, 1) * policy logits + bump * correction,
        // bump = relu(gate - threshold). Below the threshold the residual is
        // exactly zero and the policy is untouched.
        const raw = f32(gate[h] - bumpThreshold);
        const bump = raw > 0 ? raw : 0;
        const open = f32(1 - bump);
        const scale = open > 1 ? 1 : open > 0 ? open : 0;
        const ew = flatCache(R, `heads.${h}`);
        const eb = Float32Array.from(R[`heads.${h}.bias`]);
        linearInto(extra, res, ew, eb, res.length);
        for (let k = 0; k < size; k += 1) {
          logits[offset + k] = f32(f32(scale * logits[offset + k]) + f32(bump * extra[k]));
        }
      }
      let best = 0;
      for (let k = 1; k < size; k += 1) {
        if (logits[offset + k] > logits[offset + best]) best = k;
      }
      action[h] = best;
    }
    return action.slice();
  };
  return { act, obsDim: dim };
}

// The residual branch is optional and rare; flatten its weights on first use.
const residualCache = new Map();
function flatCache(R, name) {
  let w = residualCache.get(name);
  if (!w) {
    w = flat(R[`${name}.weight`]);
    residualCache.set(name, w);
  }
  return w;
}
