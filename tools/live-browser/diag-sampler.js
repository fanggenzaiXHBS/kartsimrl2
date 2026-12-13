/*
 * KartSim live-policy diagnostic sampler (16 ms).
 *
 * Inject after the live policy script, before starting a timed run. It never
 * touches input. After the run, read:
 *
 *   window.__diag.trace      // per-16ms speed/position/action/state/wall
 *   window.__diag.stalls     // frame gaps > 80 ms
 *   window.__diag.wallTicks  // sampled collisionMotionHit count
 *
 * Use it to distinguish a policy loop/frame stall from the car getting stuck
 * at a wall or a specific corner.
 */
(() => {
  window.__diag = { trace: [], stalls: [], wallTicks: 0, last: null };
  const sample = () => {
    const app = window.__kartRenderQaApp;
    const life = app?.raceSession?.lifecycle ?? app?.session?.lifecycle;
    const vehicle = app?.raceSession?.physics ?? app?.session?.physics;
    const run = window.__kartPolicyRun;
    if (life?.phase !== 2 || !vehicle || !run) {
      window.__diag.last = null;
      return;
    }
    const now = performance.now();
    const t = (life.effectiveTime(now) - life.startAtMs) >>> 0;
    const speed = vehicle.displaySpeedKmh?.() ?? 0;
    const position = vehicle.body?.position;
    const action = Array.isArray(run.prev) ? run.prev.slice() : [];
    if (window.__diag.last) {
      const gap = now - window.__diag.last.now;
      if (gap > 80) {
        window.__diag.stalls.push({
          kind: "frameGap", gap: +gap.toFixed(1), t,
          speed: +speed.toFixed(1),
          x: position ? +position.x.toFixed(1) : null,
          z: position ? +position.z.toFixed(1) : null,
          action,
        });
      }
    }
    if (vehicle.runtime?.collisionMotionHit) window.__diag.wallTicks += 1;
    window.__diag.trace.push({
      now: +now.toFixed(0), t,
      speed: +speed.toFixed(1),
      x: position ? +position.x.toFixed(1) : null,
      y: position ? +position.y.toFixed(1) : null,
      z: position ? +position.z.toFixed(1) : null,
      action,
      state: vehicle.runtime?.physicsState,
      drift: !!vehicle.state?.drifting,
      wall: !!vehicle.runtime?.collisionMotionHit,
    });
    if (window.__diag.trace.length > 20000) window.__diag.trace.shift();
    window.__diag.last = { now, t };
  };
  setInterval(sample, 16);
  return "diag installed";
})();
