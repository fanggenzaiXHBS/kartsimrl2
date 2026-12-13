/*
 * Deterministic browser race driver.
 *
 * Inject after tools/live-browser/policy-page.deterministic.template.js while
 * the game is at time-attack Ready. The policy template exposes
 * window.__kartPolicy (state/decide/apply/releaseAll) and has no timer.
 *
 * Why this exists: the game's normal presentation scheduler advances physics
 * on wall-clock frames (about 1-9 ms per frame, ~500 frames/s, only ~60
 * rendered). An independent 4 ms policy timer therefore applied the first
 * action 1.9-6.8 ms after GO and physics slices alternated 1/2/3 ms, so the
 * same argmax policy produced different trajectories and crash counts.
 *
 * This driver stops that scheduler, replaces performance.now with a logical
 * clock, and steps the real game update path exactly 4 ms at a time. The
 * countdown is replayed from startAtMs - 7000; decision 0 is evaluated at
 * the start line and applied before the zero-time GO frame; every following
 * decision is PER_DECISION x 4 ms apart. Rendering happens every 4th step. The
 * logical clock is independent of wall time, so yielding cannot change the
 * simulation.
 *
 * Two full races with the final best.pt were bit-identical:
 *   110324 ms, 3448 ticks, 27582 race frames, crashCount 6, boosterCount 21.
 *
 * Read window.__detRun after the race. The driver restores performance.now
 * and the presentation scheduler when it finishes or fails.
 */
(() => {
  if (window.__detRun?.running) return "already-running";
  const app = window.__kartRenderQaApp;
  const policy = window.__kartPolicy;
  if (!app || !policy) return "no-app-or-policy";
  if (!globalThis.__deterministicMathInstalled) return "missing-deterministic-math";
  const DT = Number(policy.DT ?? 32);
  const PER_DECISION = DT / 4;
  const state = {
    running: true,
    done: false,
    finishMs: null,
    decisionMs: DT,
    crashCount: null,
    countdownFrames: 0,
    raceFrames: 0,
    decisions: 0,
    slot: null,
    startAt: null,
    wallStart: null,
    wallFinish: null,
    samples: [],
    trace: [],
    errors: [],
    ticks: 0,
    capped: false,
    actionLog: [],
  };
  // 240 s of game time, the same limit as the headless env's race timeout.
  const MAX_DECISIONS = Number(window.__detRunMaxDecisions ?? Math.ceil(240000 / DT));
  const SAMPLE_STRIDE = Math.max(1, Number(window.__detRunSampleStride ?? 31));
  window.__detRun = state;
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  // Full per-decision state for the browser/headless parity checklist.
  const snapshot = (physics, decision) => ({
    i: decision,
    t: decision * DT,
    x: physics.body.position.x,
    y: physics.body.position.y,
    z: physics.body.position.z,
    speed: physics.displaySpeedKmh(),
    localForward: physics.runtime.localForwardSpeed,
    localRight: physics.runtime.localRightSpeed,
    physicsState: physics.runtime.physicsState,
    nitro: physics.state.nitro,
    instantGauge: physics.runtime.instantGauge,
    animationSlot: physics.runtime.animationSlot,
    ticks: policy.state.ticks,
  });

  async function forceGhostSlotZero() {
    const library = app.replayLibrary;
    const key = app.currentGhostRecordKey?.();
    if (library && key) {
      try {
        const record = await library.ghostStore.get(key);
        if (record?.participants?.[0]?.equipment &&
          record.participants[0].equipment.startSlot !== 0) {
          record.participants[0].equipment.startSlot = 0;
          await library.ghostStore.put(key, record);
        }
      } catch (error) { state.errors.push("ghost-store:" + String(error)); }
    }
    const ghost = app.session?.ghosts?.[0];
    if (ghost && ghost.startSlot !== 0) ghost.startSlot = 0;
  }

  (async () => {
    let sched;
    let originalRequest;
    let realNow;
    try {
      const ready = app.readyCoordinator?.activeTimeAttackReady;
      if (!ready?.shown) throw new Error("no-ready");
      await forceGhostSlotZero();
      try { app.input.cancelAll?.(); } catch (error) { /* no queue */ }
      policy.state.active = true;
      policy.state.ticks = 0;
      policy.state.errors.length = 0;
      policy.state.log.length = 0;
      policy.state.prev = policy.NEUTRAL.slice();

      state.wallStart = Date.now();
      ready.activateButton("training");
      for (let i = 0; i < 2000; i += 1) {
        if (app.session?.lifecycle?.phase === 1) break;
        await wait(5);
      }
      const life = app.session.lifecycle;
      if (life.phase !== 1) throw new Error(`phase1-timeout:${life.phase}`);
      const physics = app.session.physics;
      const startAt = life.startAtMs;
      state.startAt = startAt;
      state.slot = app.currentPlayerSlot;

      const presenter = app.presenter;
      sched = presenter.presentationScheduler;
      originalRequest = sched.request.bind(sched);
      realNow = performance.now.bind(performance);
      sched.request = () => 0;
      sched.cancel();

      let fake = startAt - 7000;
      performance.now = () => fake;
      presenter.previousRenderTime = fake / 1000;
      presenter.presentationClockMs = fake;
      life.countdownSubstate = 0;
      physics.synchronizeClock(life.effectiveTime(fake));

      let frameCounter = 0;
      const frame = (render) => {
        sched.lastFramePresents = render;
        presenter.updateAndRender(fake);
        if (life.phase === 1) state.countdownFrames += 1;
        else state.raceFrames += 1;
        frameCounter += 1;
      };

      // Countdown on the same 4 ms grid; it starts 7000 ms before GO, which is
      // divisible by 4, so every countdown threshold lands on a frame.
      while (fake < startAt - 4) {
        fake += 4;
        frame((frameCounter % 4) === 0);
      }

      // Decision 0 is evaluated on the start-line state at synthetic t=0 and
      // applied before the zero-time GO frame; the next PER_DECISION x 4 ms
      // frames are the first decision interval of race physics, exactly like
      // the headless step().
      state.trace.push(snapshot(physics, 0));
      const action0 = policy.decide(physics, 0, startAt);
      if (!action0) throw new Error("policy-decision-0-failed");
      state.actionLog.push(action0.slice());
      state.decisions = 1;

      fake = startAt;
      physics.synchronizeClock(life.effectiveTime(fake));
      frame(true);

      let decision = 0;
      while (life.phase === 2 && life.finishElapsedMs === 0 &&
             state.decisions < MAX_DECISIONS) {
        // The zero-time GO frame still consumes one 4 ms physics step in the
        // game's clock bookkeeping. The first decision interval therefore
        // needs PER_DECISION - 1 explicit 4 ms updates; every later interval
        // needs PER_DECISION.
        const updates = state.decisions === 1 ? PER_DECISION - 1 : PER_DECISION;
        for (let i = 0; i < updates; i += 1) {
          fake += 4;
          frame((i % 4) === 3);
          if (life.finishElapsedMs !== 0 || life.phase !== 2) break;
        }
        if (life.finishElapsedMs !== 0 || life.phase !== 2) {
          state.samples.push({
            elapsedMs: life.finishElapsedMs,
            finish: true,
            x: physics.body.position.x,
            y: physics.body.position.y,
            z: physics.body.position.z,
            speed: physics.displaySpeedKmh(),
            clockLast: physics.clock?.lastMs,
            animationSlot: physics.runtime.numbers?.[50],
            ticks: policy.state.ticks,
          });
          state.trace.push({ ...snapshot(physics, state.decisions),
            t: life.finishElapsedMs, finish: true });
          break;
        }
        decision += 1;
        state.trace.push(snapshot(physics, decision));
        const action = policy.decide(physics, decision * DT, fake);
        if (!action) throw new Error(`policy-decision-${decision}-failed`);
        state.actionLog.push(action.slice());
        state.decisions += 1;
        if ((decision % SAMPLE_STRIDE) === 0) {
          state.samples.push({
            elapsedMs: decision * DT,
            x: physics.body.position.x,
            y: physics.body.position.y,
            z: physics.body.position.z,
            speed: physics.displaySpeedKmh(),
            ticks: policy.state.ticks,
            clockLast: physics.clock?.lastMs,
            animationSlot: physics.runtime.numbers?.[50],
          });
        }
        // Yield so the DOM overlay and CDP stay responsive; the logical clock
        // is fixed, so yielding cannot change the simulation.
        await wait(0);
      }

      state.finishMs = life.finishElapsedMs;
      state.ticks = policy.state.ticks;
      state.phase = life.phase;
      state.capped = state.decisions >= MAX_DECISIONS && life.finishElapsedMs === 0;
      state.wallFinish = Date.now();
      try {
        state.crashCount = physics.timeAttackResultCounts?.();
      } catch (error) { state.errors.push("result-counts:" + String(error)); }
    } catch (error) {
      state.errors.push(String(error));
    } finally {
      try {
        if (realNow) performance.now = realNow;
        if (sched && originalRequest) {
          sched.request = originalRequest;
          app.presenter.start();
        }
      } catch (error) { state.errors.push("restore:" + String(error)); }
      state.done = true;
      state.running = false;
    }
  })();
  return "det-run-armed";
})()
