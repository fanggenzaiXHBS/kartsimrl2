/**
 * Portable fdlibm exp/atan2.
 *
 * V8's Math.exp and Math.atan2 are not bit-identical between Node and Chrome
 * (Node 22 V8 12.4 and Chrome 158 differ at the last bit for some inputs).
 * That difference is enough to flip a 1-ulp steering decay in the native
 * physics, which suspension amplification turns into a different race line.
 * These pure-JS ports use only IEEE-exact operations, so every JS engine
 * produces the same bits. installDeterministicMath() replaces the two
 * built-ins; env/world.mjs installs them for headless training/evaluation and
 * tools/live-browser/deterministic-math.js installs the same code in Chrome.
 */
// Deterministic fdlibm exp/atan2 ports (bit-exact across JS engines).
const buf = new ArrayBuffer(8);
const dv = new DataView(buf);
function hiWord(x) { dv.setFloat64(0, x, false); return dv.getUint32(0, false); }
function loWord(x) { dv.setFloat64(0, x, false); return dv.getUint32(4, false); }
function withHiWord(x, hi) {
  dv.setFloat64(0, x, false);
  dv.setUint32(0, hi >>> 0, false);
  return dv.getFloat64(0, false);
}
const one = 1.0;
const halF = [0.5, -0.5];
const huge = 1.0e300;
const twom1000 = 9.33263618503218878990e-302;
const o_threshold = 7.09782712893383973096e+02;
const u_threshold = -7.45133219101941108420e+02;
const ln2HI = [6.93147180369123816490e-01, -6.93147180369123816490e-01];
const ln2LO = [1.90821492927058770002e-10, -1.90821492927058770002e-10];
const invln2 = 1.44269504088896338700e+00;
const P1 = 1.66666666666666019037e-01;
const P2 = -2.77777777770155933842e-03;
const P3 = 6.61375632143793436117e-05;
const P4 = -1.65339022054652515390e-06;
const P5 = 4.13813679705723846039e-08;

export function deterministicExp(x) {
  let hx = hiWord(x);
  const sign = hx >>> 31;
  hx >>>= 0;
  hx &= 0x7fffffff;
  let k = 0;
  let hi = 0;
  let lo = 0;
  if (hx >= 0x40862E42) {
    if (hx >= 0x7ff00000) {
      const lx = loWord(x);
      if (((hx & 0xfffff) | lx) !== 0) return x + x;
      return sign ? 0.0 : x;
    }
    if (x > o_threshold) return huge * huge;
    if (x < u_threshold) return twom1000 * twom1000;
  }
  if (hx > 0x3fd62e42) {
    if (hx < 0x3FF0A2B2) {
      hi = x - ln2HI[sign];
      lo = ln2LO[sign];
      k = 1 - sign - sign;
    } else {
      k = Math.trunc(invln2 * x + halF[sign]);
      const t = k;
      hi = x - t * ln2HI[0];
      lo = t * ln2LO[0];
    }
    x = hi - lo;
  } else if (hx < 0x3e300000) {
    if (huge + x > one) return one + x;
  } else {
    k = 0;
  }
  const t = x * x;
  const c = x - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
  if (k === 0) return one - ((x * c) / (c - 2.0) - x);
  let y = one - ((lo - (x * c) / (2.0 - c)) - hi);
  if (k >= -1021) {
    dv.setFloat64(0, y, false);
    const h = dv.getUint32(0, false);
    dv.setUint32(0, (h + Math.imul(k, 0x100000)) >>> 0, false);
    return dv.getFloat64(0, false);
  }
  dv.setFloat64(0, y, false);
  const h = dv.getUint32(0, false);
  dv.setUint32(0, (h + Math.imul(k + 1000, 0x100000)) >>> 0, false);
  return dv.getFloat64(0, false) * twom1000;
}

export function bits(x) {
  dv.setFloat64(0, x, false);
  return (dv.getUint32(0, false) >>> 0).toString(16).padStart(8, '0') + (dv.getUint32(4, false) >>> 0).toString(16).padStart(8, '0');
}

const atanhi = [
  4.63647609000806093515e-01, 7.85398163397448278999e-01,
  9.82793723247329054082e-01, 1.57079632679489655800e+00,
];
const atanlo = [
  2.26987774529616870924e-17, 3.06161699786838301793e-17,
  1.39033110312309984516e-17, 6.12323399573676603587e-17,
];
const aT = [
  3.33333333333329318027e-01, -1.99999999998764832476e-01,
  1.42857142725034663711e-01, -1.11111104054623557880e-01,
  9.09088713343650656196e-02, -7.69187620504482999495e-02,
  6.66107313738753120669e-02, -5.83357013379057348645e-02,
  4.97687799461593236017e-02, -3.65315727442169155270e-02,
  1.62858201153657823623e-02,
];
const tiny = 1.0e-300;
const pi_o_4 = 7.8539816339744827900e-01;
const pi_o_2 = 1.5707963267948965580e+00;
const pi = 3.1415926535897931160e+00;
const pi_lo = 1.2246467991473531772e-16;

export function deterministicAtan(x) {
  const hx = hiWord(x);
  const sign = hx >>> 31;
  const ix = hx & 0x7fffffff;
  if (ix >= 0x44100000) {
    const low = loWord(x);
    if (ix > 0x7ff00000 || (ix === 0x7ff00000 && low !== 0)) return x + x;
    return sign ? -atanhi[3] - atanlo[3] : atanhi[3] + atanlo[3];
  }
  let id;
  if (ix < 0x3fdc0000) {
    if (ix < 0x3e400000 && huge + x > one) return x;
    id = -1;
  } else {
    x = Math.abs(x);
    if (ix < 0x3ff30000) {
      if (ix < 0x3fe60000) { id = 0; x = (2.0 * x - one) / (2.0 + x); }
      else { id = 1; x = (x - one) / (x + one); }
    } else if (ix < 0x40038000) {
      id = 2; x = (x - 1.5) / (one + 1.5 * x);
    } else {
      id = 3; x = -1.0 / x;
    }
  }
  const z = x * x;
  const w = z * z;
  const s1 = z * (aT[0] + w * (aT[2] + w * (aT[4] + w * (aT[6] + w * (aT[8] + w * aT[10])))));
  const s2 = w * (aT[1] + w * (aT[3] + w * (aT[5] + w * (aT[7] + w * aT[9]))));
  if (id < 0) return x - x * (s1 + s2);
  const r = atanhi[id] - ((x * (s1 + s2) - atanlo[id]) - x);
  return sign ? -r : r;
}

export function deterministicAtan2(y, x) {
  const hx = hiWord(x); const lx = loWord(x); const ix = hx & 0x7fffffff;
  const hy = hiWord(y); const ly = loWord(y); const iy = hy & 0x7fffffff;
  const signX = hx >>> 31;
  const signY = hy >>> 31;
  if (ix > 0x7ff00000 || (ix === 0x7ff00000 && lx !== 0) ||
      iy > 0x7ff00000 || (iy === 0x7ff00000 && ly !== 0)) return x + y;
  if (hx === 0x3ff00000 && lx === 0) return deterministicAtan(y);
  const m = signY | (signX << 1);
  if ((iy | ly) === 0) {
    if (m === 0 || m === 1) return y;
    if (m === 2) return pi + tiny;
    return -pi - tiny;
  }
  if ((ix | lx) === 0) return signY ? -pi_o_2 - tiny : pi_o_2 + tiny;
  if (ix === 0x7ff00000 && lx === 0) {
    if (iy === 0x7ff00000 && ly === 0) {
      if (m === 0) return pi_o_4 + tiny;
      if (m === 1) return -pi_o_4 - tiny;
      if (m === 2) return 3.0 * pi_o_4 + tiny;
      return -3.0 * pi_o_4 - tiny;
    }
    if (m === 0) return 0.0;
    if (m === 1) return -0.0;
    if (m === 2) return pi + tiny;
    return -pi - tiny;
  }
  if (iy === 0x7ff00000 && ly === 0) return signY ? -pi_o_2 - tiny : pi_o_2 + tiny;
  const k = (iy - ix) >> 20;
  let z;
  if (k > 60) z = pi_o_2 + 0.5 * pi_lo;
  else if (signX && k < -60) z = 0.0;
  else z = deterministicAtan(Math.abs(y / x));
  if (m === 0) return z;
  if (m === 1) return -z;
  if (m === 2) return pi - (z - pi_lo);
  return (z - pi_lo) - pi;
}


/** Install the portable implementations on the global Math object. */
export function installDeterministicMath() {
  if (globalThis.__deterministicMathInstalled) return false;
  globalThis.__deterministicMathInstalled = true;
  Math.exp = deterministicExp;
  Math.atan2 = deterministicAtan2;
  return true;
}

installDeterministicMath();
