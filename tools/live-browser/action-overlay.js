/*
 * KartSim live-policy action overlay.
 *
 * Standalone page plugin: inject after the live policy script. It reads
 * window.__kartPolicyRun.prev every 16 ms and renders the current five action
 * heads as a keyboard cluster in the bottom-right corner of the game page.
 * It never touches input (pointer-events: none), so it cannot affect driving.
 *
 * Action order: [direction, throttle, drift, nitro, instant]
 *   direction 0 none / 1 left / 2 right / 3 both
 *   throttle  0 forward / 1 release / 2 reverse
 *   drift     0 off / 1 on
 *   nitro     0 idle / 1 press edge
 *   instant   0 idle / 1 press edge
 *
 * What lights up: the game's actual input state, never a timer.
 *   arrows / Shift  lit exactly while the action sits in the input queue's
 *                   held set (touchActions)
 *   Ctrl / X        lit for exactly the one update in which the queue drained
 *                   their keydown -> keyup pair. The policy taps these keys
 *                   (down and up in the same dispatch), so their true held
 *                   duration is one frame, not a fixed 140 ms pulse.
 * The input queue is the source of truth, so the display follows the same keys
 * the vehicle receives. The raw action is printed at the bottom.
 *
 * Layout (Up is directly above Down, Shift above Ctrl, X adjacent to Ctrl):
 *
 *   [  Shift  ]        [ ↑ ]
 *   [ Ctrl ][ X ][ ← ][ ↓ ][ → ]
 *
 * Shift/Ctrl/X are the same wide key width; the four arrows use the standard
 * inverted-T cluster.
 */
(() => {
  const ID = "kart-action-overlay";
  let root = document.getElementById(ID);
  if (!root) {
    root = document.createElement("div");
    root.id = ID;
    root.innerHTML = `
      <style>
        #${ID} {
          position: fixed; right: 14px; bottom: 14px; z-index: 2147483647;
          pointer-events: none; user-select: none;
          font: 12px/1.4 -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
          color: #e8f0ff; background: rgba(8, 12, 20, 0.80);
          border: 1px solid rgba(120, 180, 255, 0.38); border-radius: 10px;
          padding: 9px 11px 8px; width: 206px;
          box-shadow: 0 4px 18px rgba(0, 0, 0, 0.45);
          backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px);
        }
        #${ID} .khead { display: flex; justify-content: space-between; align-items: center;
          margin-bottom: 7px; color: #9fb6d6; font-size: 11px; letter-spacing: .04em; }
        #${ID} .kdot { display: inline-block; width: 6px; height: 6px; border-radius: 50%;
          background: #6b7a90; margin-right: 5px; vertical-align: 1px; }
        #${ID} .kok .kdot { background: #49d17d; box-shadow: 0 0 6px #49d17d; }
        #${ID} .koff .kdot { background: #e06060; }
        #${ID} .kgrid { display: grid; grid-template-columns: repeat(7, 1fr);
          grid-auto-rows: 25px; gap: 4px; width: 182px; }
        #${ID} .key { display: flex; align-items: center; justify-content: center;
          border-radius: 5px; background: rgba(255, 255, 255, 0.075);
          color: rgba(255, 255, 255, 0.38); font-weight: 700; font-size: 11px;
          border: 1px solid rgba(255,255,255,.06); white-space: nowrap;
          transition: background .06s linear, color .06s linear, box-shadow .06s linear; }
        #${ID} .wide { grid-column: span 2; }
        #${ID} .up    { grid-column: 6; grid-row: 1; }
        #${ID} .shift { grid-column: 1 / span 2; grid-row: 1; }
        #${ID} .ctrl  { grid-column: 1 / span 2; grid-row: 2; }
        #${ID} .x     { grid-column: 3 / span 2; grid-row: 2; }
        #${ID} .left  { grid-column: 5; grid-row: 2; }
        #${ID} .down  { grid-column: 6; grid-row: 2; }
        #${ID} .right { grid-column: 7; grid-row: 2; }
        #${ID} .key.on { color: #061014; border-color: transparent; }
        #${ID} .dir.on   { background: #58c7ff; box-shadow: 0 0 8px rgba(88,199,255,.7); }
        #${ID} .thr.on   { background: #49d17d; box-shadow: 0 0 8px rgba(73,209,125,.7); }
        #${ID} .drift.on { background: #ffa94d; box-shadow: 0 0 8px rgba(255,169,77,.7); }
        #${ID} .nitro.on { background: #c89bff; box-shadow: 0 0 8px rgba(200,155,255,.7); }
        #${ID} .inst.on  { background: #ffd75e; box-shadow: 0 0 8px rgba(255,215,94,.7); }
        #${ID} .kfoot { display: flex; justify-content: space-between; margin-top: 7px;
          padding-top: 6px; border-top: 1px solid rgba(120,180,255,.16);
          color: #8fa6c6; font: 10px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; }
      </style>
      <div class="khead"><span><span class="kdot"></span><span data-k="status">等待策略</span></span>
        <span data-k="speed"></span></div>
      <div class="kgrid">
        <b class="key wide shift drift" data-k="drift">Shift</b>
        <b class="key up thr" data-k="forward">↑</b>
        <b class="key wide ctrl nitro" data-k="nitro">Ctrl</b>
        <b class="key wide x inst" data-k="instant">X</b>
        <b class="key left dir" data-k="left">←</b>
        <b class="key down thr" data-k="reverse">↓</b>
        <b class="key right dir" data-k="right">→</b>
      </div>
      <div class="kfoot"><span data-k="raw">[0,1,0,0,0]</span><span data-k="tick">tick 0</span></div>
    `;
    (document.body || document.documentElement).appendChild(root);
  }

  const $ = (key) => root.querySelector(`[data-k="${key}"]`);
  const nodes = {
    left: $("left"), right: $("right"), forward: $("forward"), reverse: $("reverse"),
    drift: $("drift"), nitro: $("nitro"), instant: $("instant"),
  };
  const text = { status: $("status"), speed: $("speed"), raw: $("raw"), tick: $("tick") };
  const setOn = (node, value) => { if (node) node.classList.toggle("on", !!value); };
  const setStatus = (label, state) => {
    if (!text.status) return;
    text.status.textContent = label;
    const head = text.status.closest(".khead");
    if (head) head.classList.toggle("kok", state === "run");
    if (head) head.classList.toggle("koff", state === "stop");
  };
  const dimAll = () => { for (const node of Object.values(nodes)) setOn(node, false); };

  // The game's input queue is the source of truth: held actions stay in
  // touchActions, while nitro/instant are a down+up pair drained in one frame.
  const TAP_ACTIONS = [5, 8];
  const tapCount = { 5: 0, 8: 0 };
  const tapSeen = { 5: 0, 8: 0 };
  let tapFlash = { 5: false, 8: false };
  const headPrev = { nitro: 0, instant: 0 };
  const resetHeads = () => {
    headPrev.nitro = 0;
    headPrev.instant = 0;
    tapFlash = { 5: false, 8: false };
  };

  function hookInput(input) {
    if (!input || typeof input.drain !== "function") return false;
    if (input.__kartOverlayDrainHook) return true;
    const original = input.drain;
    const wrapped = function (...args) {
      const result = original.apply(this, args);
      const transitions = result && result.transitions;
      if (Array.isArray(transitions)) {
        for (const transition of transitions) {
          if (transition && transition.down && TAP_ACTIONS.includes(transition.action)) {
            tapCount[transition.action] += 1;
          }
        }
      }
      return result;
    };
    input.drain = wrapped;
    input.__kartOverlayDrainHook = wrapped;
    return true;
  }

  const update = () => {
    const run = window.__kartPolicyRun;
    if (!run) {
      setStatus("等待策略", "wait");
      dimAll();
      resetHeads();
      return;
    }
    if (!run.active) {
      setStatus("策略停止", "stop");
      dimAll();
      resetHeads();
      return;
    }
    const app = window.__kartRenderQaApp;
    hookInput(app && app.input);
    const held = app && app.input && app.input.touchActions instanceof Set
      ? app.input.touchActions : null;
    const phase = app?.raceSession?.lifecycle?.phase ?? app?.session?.lifecycle?.phase ?? null;
    if (phase !== 2) {
      setStatus(phase === 1 ? "等待发车" : phase >= 3 ? "已完赛" : "等待比赛", "wait");
      dimAll();
      resetHeads();
      if (text.raw) text.raw.textContent = "[0,1,0,0,0]";
      if (text.tick) text.tick.textContent = `tick ${run.ticks | 0}`;
      return;
    }
    const action = Array.isArray(run.prev) ? run.prev : [0, 1, 0, 0, 0];
    const dir = action[0] | 0, thr = action[1] | 0, drift = action[2] | 0;
    const nitro = action[3] | 0, instant = action[4] | 0;
    for (const id of TAP_ACTIONS) {
      if (tapCount[id] !== tapSeen[id]) {
        tapSeen[id] = tapCount[id];
        tapFlash[id] = true;
      }
    }
    // Fallback only when the input queue is not exposed: flash the same one
    // update on the action-head edge.
    if (!held) {
      if (nitro === 1 && headPrev.nitro === 0) tapFlash[5] = true;
      if (instant === 1 && headPrev.instant === 0) tapFlash[8] = true;
      headPrev.nitro = nitro;
      headPrev.instant = instant;
    }

    setOn(nodes.left, held ? held.has(0) : (dir === 1 || dir === 3));
    setOn(nodes.right, held ? held.has(1) : (dir === 2 || dir === 3));
    setOn(nodes.forward, held ? held.has(2) : thr === 0);
    setOn(nodes.reverse, held ? held.has(3) : thr === 2);
    setOn(nodes.drift, held ? held.has(4) : drift === 1);
    setOn(nodes.nitro, tapFlash[5]);
    setOn(nodes.instant, tapFlash[8]);
    // A tap lights for exactly this one update (the frame the queue drained).
    tapFlash = { 5: false, 8: false };

    if (text.raw) text.raw.textContent = `[${action.join(",")}]`;
    if (text.tick) text.tick.textContent = `tick ${run.ticks | 0}`;
    if (text.speed) {
      let kmh = null;
      try {
        kmh = window.__kartRenderQaApp?.session?.physics?.displaySpeedKmh?.();
      } catch (error) { /* page is between sessions */ }
      text.speed.textContent = Number.isFinite(kmh) ? `${kmh.toFixed(0)} km/h` : "";
    }
    setStatus("运行中", "run");
  };

  update();
  setInterval(update, 16);
})();
