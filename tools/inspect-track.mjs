import { loadKartSimWorld } from "../env/world.mjs";
import { buildTrackProvider } from "../env/provider.mjs";
const trackFile = process.argv[2] || "track_northeu_R01.rho";
const trackId = process.argv[3] || "northeu_R01";
const world = await loadKartSimWorld({ trackFile, trackId });
const provider = buildTrackProvider(world.track, world.lapPath);
console.log(JSON.stringify({ track: world.trackId, lapLength: world.lapPath.lapLength,
  sections: world.lapPath.path.length, first: world.lapPath.firstSection,
  last: world.lapPath.lastSection, start: world.start,
  startPos: world.frameAtDistance(0).position }, null, 2));
const secs = world.track.sections;
console.log('track.sections', secs.length);
const forks=[];
for (let i=0;i<secs.length;i++){ const s=secs[i]; if ((s.outgoing||[]).length>1) forks.push({i,len:+s.length.toFixed(1),out:s.outgoing.map(o=>({sec:o.section,at:o.at,dist:o.distance}))}); }
console.log('forks', forks.length); console.log(JSON.stringify(forks.slice(0,30),null,2));

// --- main-path elevation / geometry profile ---
const L = provider.lapLength;
const N = Math.round(L);
const ys = new Float64Array(N + 1), slopes = new Float64Array(N + 1);
const widths = new Float64Array(N + 1), surf = new Uint8Array(N + 1);
for (let i = 0; i <= N; i++) {
  const c = provider.sample(i % L);
  ys[i] = c.position.y; slopes[i] = c.forward.y; widths[i] = Math.min(c.leftWidth, c.rightWidth);
  surf[i] = c.surface;
}
let ymin = Infinity, ymax = -Infinity, ascent = 0, descent = 0;
for (let i = 0; i <= N; i++) { ymin = Math.min(ymin, ys[i]); ymax = Math.max(ymax, ys[i]); }
const dy = [];
for (let i = 1; i < N; i++) {
  const d = ys[i] - ys[i-1];
  if (d > 0) ascent += d; else descent -= d;
  dy.push({ s: i, d, y: ys[i], slope: slopes[i] });
}
console.log('elevation', { ymin: +ymin.toFixed(1), ymax: +ymax.toFixed(1), ascent: +ascent.toFixed(1), descent: +descent.toFixed(1) });
dy.sort((a,b)=>Math.abs(b.d)-Math.abs(a.d));
console.log('top vertical steps (1m):', dy.slice(0,20).map(o=>({s:o.s,dy:+o.d.toFixed(2),y:+o.y.toFixed(1),slope:+o.slope.toFixed(2)})));
const steep = dy.filter(o=>Math.abs(o.d)>0.8).map(o=>o.s);
console.log('steep |dy|>0.8m count', steep.length, 'ranges sample', steep.slice(0,40));
const surfNames = ['road','dirt','slip','rail','other'];
const cnt = {}; for (const s of surf) cnt[surfNames[s]] = (cnt[surfNames[s]]||0)+1;
console.log('surface metres', cnt);
console.log('width min/max', Math.min(...widths).toFixed(1), Math.max(...widths).toFixed(1));

// section summary
const pathEntries = world.lapPath.path;
console.log('sections (main path): idx start len y0 y1 width surface');
for (const e of pathEntries) {
  const sec = e.section; const f = sec.frames || [];
  const y0 = f[0]?.position?.y, y1 = f[f.length-1]?.position?.y;
  const mid = provider.sample(e.start + e.length/2);
  console.log([e.index, +e.start.toFixed(1), +e.length.toFixed(1),
    y0!=null?+y0.toFixed(1):null, y1!=null?+y1.toFixed(1):null,
    +Math.min(mid.leftWidth,mid.rightWidth).toFixed(1), surfNames[mid.surface]].join(' '));
}
