/*
 * Run N clean time-attack races with the already-injected live policy.
 *
 * Inject after the fixed-step policy and action overlay, while the game is at
 * the time-attack Ready screen. The controller starts each race from Ready,
 * waits for the finish, records finishElapsedMs/ticks/slot, and returns to
 * Ready for the next run. It does not touch input directly; the policy does.
 *
 * Two details matter for comparable runs:
 *   1. The Ready object is recreated between races, so resolve
 *      app.readyCoordinator.activeTimeAttackReady on every iteration instead
 *      of keeping the object captured at injection time.
 *   2. Time-attack allocates the player the lowest free start slot. To pin the
 *      player to slot 1 (the headless DEFAULT_START_SLOT), keep the active
 *      ghost's equipment.startSlot at 0 in both ghostStore and session.ghosts.
 *      The game may overwrite the record after a run, so force it every time.
 *
 * Read window.__experiment after the runs:
 *   { running, done, runs: [{ i, finishMs, ticks, slot, errors, at }],
 *     errors, log }
 */
(() => {
  const app = window.__kartRenderQaApp;
  const policy = window.__kartPolicyRun;
  if (!app || !policy) return "no-app-or-policy";

  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const life = () => app?.session?.lifecycle;
  const readyNow = () => app?.readyCoordinator?.activeTimeAttackReady;
  const snap = () => {
    const current = life();
    return {
      phase: current?.phase ?? null,
      finish: current?.finishElapsedMs ?? 0,
      ready: !!readyNow()?.shown,
      slot: app?.currentPlayerSlot ?? null,
      ticks: policy?.ticks ?? 0,
      transition: !!app?.racePageTransition,
    };
  };

  window.__experiment = { running: false, done: false, runs: [], errors: [], log: [] };
  const experiment = window.__experiment;

  async function waitFor(predicate, timeoutMs, label) {
    const started = performance.now();
    while (performance.now() - started < timeoutMs) {
      const value = snap();
      if (predicate(value)) return value;
      await wait(250);
    }
    throw new Error(`timeout:${label}:${JSON.stringify(snap())}`);
  }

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
          experiment.log.push({ at: new Date().toISOString(), fix: "ghostStore" });
        }
      } catch (error) {
        experiment.log.push({ at: new Date().toISOString(), fixError: String(error) });
      }
    }
    const ghost = app.session?.ghosts?.[0];
    if (ghost && ghost.startSlot !== 0) {
      ghost.startSlot = 0;
      experiment.log.push({ at: new Date().toISOString(), fix: "session.ghosts" });
    }
  }

  async function ensureReady() {
    for (let i = 0; i < 120; i += 1) {
      const value = snap();
      if (value.ready && (value.phase === 0 || value.phase === 4)) return value;
      if (value.phase === 4 && !value.ready) {
        const button = [...document.querySelectorAll(".pause-overlay button")]
          .find((node) => node.offsetParent !== null && /返回 READY/.test(node.textContent || ""));
        if (button && !value.transition) {
          try { button.click(); } catch (error) { /* transient overlay */ }
        }
      }
      await wait(250);
    }
    throw new Error(`timeout:ready:${JSON.stringify(snap())}`);
  }

  const runOnce = async (index) => {
    await ensureReady();
    await forceGhostSlotZero();
    const ready = readyNow();
    if (!ready?.shown) throw new Error(`no-current-ready:${JSON.stringify(snap())}`);

    const beforeTicks = policy.ticks ?? 0;
    ready.activateButton("training");
    const started = await waitFor((value) => value.phase === 2, 30000, `phase2-${index}`);
    const slot = started.slot;
    const finished = await waitFor(
      (value) => value.finish > 0 && value.phase >= 3,
      180000,
      `finish-${index}`,
    );
    experiment.runs.push({
      i: index,
      finishMs: finished.finish,
      ticks: (policy.ticks ?? 0) - beforeTicks,
      slot,
      errors: policy.errors?.slice(-3) ?? [],
      at: new Date().toISOString(),
    });
    await waitFor((value) => value.phase === 4 || value.ready, 30000, `result-${index}`);
    await wait(1000);
  };

  const runAll = async (count) => {
    experiment.running = true;
    try {
      for (let i = 0; i < count; i += 1) await runOnce(i);
      experiment.done = true;
    } catch (error) {
      experiment.errors.push(String(error));
      experiment.done = true;
    }
    experiment.running = false;
  };

  runAll(Number(window.__experimentCount ?? 10));
  return "experiment started";
})();
