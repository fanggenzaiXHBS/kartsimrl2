#!/usr/bin/env node
/**
 * One-command browser demo for a KartSimRL2 checkpoint.
 *
 * Exports the actor, builds the page script, drives the local game tab
 * through the CDP proxy (localhost:3456), runs one time-attack race and
 * reports the result. The game tab must be in the foreground: a hidden tab
 * pauses requestAnimationFrame and the race start takes longer than the
 * driver's 10 s phase-1 wait.
 *
 * usage (from the repository root):
 *   node tools/live-browser/run-demo.mjs runs/<run>/best.pt
 *        [--mode deterministic|realtime]   default deterministic (bit-exact)
 *        [--decision-ms 16]
 *        [--compare exports/<name>.actions.json]   headless action log to diff
 *        [--no-start]                        inject and clean up, no race
 *        [--out runs/live-browser/demo-<ts>.json]
 *
 * Modes:
 *   deterministic  logical clock, exact 4 ms steps, one decision per 16 ms.
 *                  Reproduces the headless trajectory bit for bit.
 *   realtime       the game's own scheduler (1-9 ms wall-clock slices). The
 *                  same policy lands 0-9 ms late on irregular intervals, so
 *                  the result is a demonstration, not a reproduction.
 *
 * Every race overwrites the game's own record and "我的幻影" on that account.
 */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..", "..");
const PROXY = process.env.CDP_PROXY ?? "http://localhost:3456";
const GAME_URL = process.env.KARTSIM_URL ?? "http://127.0.0.1:8780/";
const CHROME_APP = process.env.CHROME_APP ?? "Google Chrome";
const PYTHON = process.env.PYTHON ?? path.join(ROOT, ".venv", "bin", "python");

const argv = process.argv.slice(2);
const checkpoint = argv.find((a) => !a.startsWith("--"));
const opt = (name, fallback) => {
  const i = argv.indexOf(name);
  return i >= 0 ? argv[i + 1] : fallback;
};
const flag = (name) => argv.includes(name);
if (!checkpoint) {
  console.error("usage: node tools/live-browser/run-demo.mjs <checkpoint> "
    + "[--mode deterministic|realtime] [--decision-ms 16] "
    + "[--compare exports/<name>.actions.json] [--no-start] [--out file.json]");
  process.exit(2);
}
if (!fs.existsSync(path.resolve(ROOT, checkpoint))) {
  console.error(`checkpoint not found: ${checkpoint}`);
  process.exit(2);
}
const mode = opt("--mode", "deterministic");
if (mode !== "deterministic" && mode !== "realtime") {
  console.error(`--mode must be deterministic or realtime; got ${mode}`);
  process.exit(2);
}
const decisionMs = Number(opt("--decision-ms", "16"));
const comparePath = opt("--compare", null);
const trackOverride = opt("--track", null);
const noStart = flag("--no-start");
const stamp = new Date().toISOString().replace(/[:.]/g, "-");
const outPath = path.resolve(ROOT, opt("--out",
  path.join("runs", "live-browser", `demo-${stamp}.json`)));
const tmpDir = fs.mkdtempSync("/tmp/kartsim-demo-");

const t0 = Date.now();
const elapsed = () => ((Date.now() - t0) / 1000).toFixed(1);
const log = (message) => console.log(`[${elapsed().padStart(6)}s] ${message}`);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const stages = {};

function run(cmd, args, env = {}) {
  const result = spawnSync(cmd, args, {
    cwd: ROOT, env: { ...process.env, ...env }, encoding: "utf8", maxBuffer: 1 << 26,
  });
  if (result.status !== 0) {
    throw new Error(`${cmd} ${args.join(" ")} failed (${result.status}): `
      + `${(result.stderr || result.stdout || "").slice(-600)}`);
  }
  return (result.stdout || "").trim();
}

async function proxyGet(route) {
  const response = await fetch(PROXY + route);
  if (!response.ok) throw new Error(`GET ${route} -> ${response.status}`);
  return response.json();
}

async function proxyEval(targetId, code) {
  const response = await fetch(`${PROXY}/eval?target=${targetId}`, {
    method: "POST", body: code, headers: { "Content-Type": "text/plain" },
  });
  return response.json().catch(() => ({}));
}

async function evalJson(targetId, code) {
  const data = await proxyEval(targetId, code);
  if (data.error !== undefined) throw new Error(`eval failed: ${data.error}`);
  return JSON.parse(data.value);
}

const STATE_JS = `(() => {
  const app = window.__kartRenderQaApp;
  const life = app && app.session && app.session.lifecycle;
  const ready = app && app.readyCoordinator && app.readyCoordinator.activeTimeAttackReady;
  const text = (document.body.innerText || "").replace(/\\s+/g, " ");
  return JSON.stringify({
    hasApp: !!app, phase: life ? life.phase : null, readyShown: !!(ready && ready.shown),
    lobby: /计时挑战赛/.test(text), visibility: document.visibilityState,
    track: ready && ready.options ? ready.options.trackId : null,
    staleRun: !!window.__detRun,
  });
})()`;

const CLICK_TIME_ATTACK_JS = `(() => {
  const all = [...document.querySelectorAll("button, a, [role=button], li, div, span")];
  const hits = all.filter((el) => /计时挑战赛/.test(el.textContent || "")
    && (el.textContent || "").trim().length < 20 && el.offsetParent !== null);
  const pick = hits[hits.length - 1];
  if (!pick) return JSON.stringify({ clicked: false });
  pick.click();
  return JSON.stringify({ clicked: true });
})()`;

const POLICY_CHECK_JS = `JSON.stringify({
  policy: !!window.__kartPolicyRun,
  overlay: !!document.getElementById("kart-action-overlay"),
})`;

const START_REALTIME_JS = `(() => {
  const app = window.__kartRenderQaApp;
  const ready = app.readyCoordinator && app.readyCoordinator.activeTimeAttackReady;
  if (!ready || !ready.shown) return JSON.stringify({ started: false });
  ready.activateButton("training");
  return JSON.stringify({ started: true });
})()`;

const DET_POLL_JS = `(() => {
  const d = window.__detRun;
  if (!d) return JSON.stringify({ missing: true });
  const app = window.__kartRenderQaApp;
  const v = app.session && app.session.physics;
  let dist = null;
  try { dist = +(app.session.track.getRouteState(v).distance).toFixed(1); } catch (e) {}
  return JSON.stringify({
    running: d.running, done: d.done, finishMs: d.finishMs, decisions: d.decisions,
    slot: d.slot, crash: d.crashCount, errors: d.errors, capped: d.capped, dist,
    speed: v ? +v.displaySpeedKmh().toFixed(1) : null,
    visibility: document.visibilityState,
  });
})()`;

const DET_RESULT_JS = `(() => {
  const d = window.__detRun;
  if (!d) return "null";
  return JSON.stringify({
    finishMs: d.finishMs, decisions: d.decisions, slot: d.slot, crash: d.crashCount,
    errors: d.errors, capped: d.capped,
    wallSec: d.wallStart && d.wallFinish ? Math.round((d.wallFinish - d.wallStart) / 1000) : null,
    actions: d.actionLog,
  });
})()`;

const RT_POLL_JS = `(() => {
  const app = window.__kartRenderQaApp;
  const life = app.session && app.session.lifecycle;
  const v = app.session && app.session.physics;
  const p = window.__kartPolicyRun;
  let dist = null, crash = null, boosters = null;
  try { dist = +(app.session.track.getRouteState(v).distance).toFixed(1); } catch (e) {}
  try { crash = v.runtime.resultCrashCount; boosters = v.runtime.resultBoosterCount; } catch (e) {}
  return JSON.stringify({
    phase: life ? life.phase : null, finishMs: life ? (life.finishElapsedMs ?? 0) : null,
    slot: app.currentPlayerSlot, ticks: p ? p.ticks : null,
    errors: p ? p.errors.slice(-2) : null, speed: v ? +v.displaySpeedKmh().toFixed(1) : null,
    dist, crash, boosters, visibility: document.visibilityState,
  });
})()`;

const CLEANUP_JS = `(() => {
  const app = window.__kartRenderQaApp;
  const p = window.__kartPolicyRun;
  if (p) p.active = false;
  for (const a of [0, 1, 2, 3, 4, 5, 8]) {
    try { app.input.setTouchAction(a, false); } catch (e) {}
  }
  const overlay = document.getElementById("kart-action-overlay");
  if (overlay) overlay.remove();
  return JSON.stringify({ policyActive: p ? p.active : null, overlayRemoved: !!overlay });
})()`;

async function findGameTab() {
  const targets = await proxyGet("/targets");
  const existing = targets.find((t) => typeof t.url === "string" && t.url.startsWith(GAME_URL));
  if (existing) return { targetId: existing.targetId, created: false };
  const created = await proxyGet(`/new?url=${encodeURIComponent(GAME_URL)}`);
  return { targetId: created.targetId, created: true };
}

async function readState(targetId) {
  return evalJson(targetId, STATE_JS).catch(() => null);
}

/** Get the tab to a clean time-attack Ready screen. */
async function ensureReady(targetId) {
  let triedFront = false;
  let reloaded = false;
  let clicked = false;
  for (let i = 0; i < 120; i += 1) {
    const state = await readState(targetId);
    if (!state || !state.hasApp) { await sleep(1000); continue; }
    if (!noStart && state.visibility !== "visible") {
      if (!triedFront) {
        triedFront = true;
        spawnSync("open", ["-a", CHROME_APP]);
        await sleep(1500);
        continue;
      }
      throw new Error(`游戏标签页不在前台（visibility=${state.visibility}）。`
        + "请切到该标签页后重新运行；隐藏标签页会让 rAF 暂停、开局超时。");
    }
    const dirty = state.phase !== 0 || state.staleRun;
    if (dirty && !reloaded) {
      reloaded = true;
      clicked = false;
      log("上一次跑法留下了状态，重载页面");
      await proxyGet(`/navigate?target=${targetId}&url=${encodeURIComponent(GAME_URL)}`);
      await sleep(3000);
      continue;
    }
    // The lobby also reports readyShown with phase 0, so the lobby text is
    // what decides: enter time attack first, then wait for its Ready screen.
    if (state.lobby) {
      if (!clicked) {
        clicked = true;
        await evalJson(targetId, CLICK_TIME_ATTACK_JS);
        log("已进入计时赛");
      }
      await sleep(1000);
      continue;
    }
    if (state.readyShown && (state.phase === 0 || state.phase === 4)) return state;
    await sleep(1000);
  }
  throw new Error("timeout: 120 s 内没有等到计时赛 READY 界面");
}

async function injectFile(targetId, file) {
  return proxyEval(targetId, fs.readFileSync(file, "utf8"));
}

const selectTrackJs = (trackId) => `(async () => {
  const target = ${JSON.stringify(trackId)};
  const app = window.__kartRenderQaApp;
  const coordinator = app && app.readyCoordinator;
  const ready = coordinator && coordinator.activeTimeAttackReady;
  if (!ready) return JSON.stringify({ ok: false, error: "no ready" });
  if (app.session && app.session.selection && app.session.selection.trackId === target) {
    return JSON.stringify({ ok: true, already: true, trackId: target });
  }
  ready.activateButton("selectTrackBtn");
  for (let i = 0; i < 80; i += 1) {
    if (coordinator.activeTrackSelect) break;
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  const picker = coordinator.activeTrackSelect;
  if (!picker) return JSON.stringify({ ok: false, error: "no picker" });
  const track = picker.options.tracks.find((item) => item.id === target);
  if (!track) return JSON.stringify({ ok: false, error: "track not in catalog" });
  picker.options.onConfirm({ kind: "track", track });
  for (let i = 0; i < 80; i += 1) {
    const current = coordinator.activeTimeAttackReady;
    if (current && current.options && current.options.trackId === target &&
        app.shell.modal !== "track-select") {
      return JSON.stringify({ ok: true, trackId: target });
    }
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  return JSON.stringify({ ok: false, error: "timeout waiting for ready",
    selected: app.session && app.session.selection ? app.session.selection.trackId : null });
})()`;

async function selectTrack(targetId, trackId) {
  const result = await evalJson(targetId, selectTrackJs(trackId));
  if (!result.ok) throw new Error(`切换赛道失败: ${JSON.stringify(result)}`);
  return result;
}

async function pollRace(targetId) {
  const deadline = Date.now() + 420000;
  let lastDist = null;
  let same = 0;
  while (Date.now() < deadline) {
    await sleep(5000);
    if (mode === "deterministic") {
      const s = await evalJson(targetId, DET_POLL_JS).catch((e) => ({ pollError: String(e) }));
      if (s.pollError || s.missing) { log(`轮询失败: ${s.pollError ?? "no __detRun"}`); continue; }
      log(`比赛: 决策 ${s.decisions}, ${s.speed ?? "?"} km/h, 距离 ${s.dist ?? "?"}`
        + (s.visibility === "visible" ? "" : `, visibility=${s.visibility}`));
      if (s.done) return { ok: s.finishMs !== null && !s.capped, state: s };
      if (s.dist !== null && s.dist === lastDist) same += 1; else same = 0;
      lastDist = s.dist;
      if (same >= 4) {
        return { ok: false, state: s, reason: "车 20 s 没有前进（疑似渲染守卫 halt 或标签页被切走）" };
      }
    } else {
      const s = await evalJson(targetId, RT_POLL_JS).catch((e) => ({ pollError: String(e) }));
      if (s.pollError) { log(`轮询失败: ${s.pollError}`); continue; }
      log(`比赛: phase ${s.phase}, tick ${s.ticks}, ${s.speed ?? "?"} km/h, 距离 ${s.dist ?? "?"}`);
      if (s.finishMs > 0 && s.phase >= 3) return { ok: true, state: s };
      if (s.phase === 4) return { ok: false, state: s, reason: "比赛结束但没有成绩" };
      if (s.dist !== null && s.dist === lastDist && s.phase === 2) same += 1; else same = 0;
      lastDist = s.dist;
      if (same >= 6) return { ok: false, state: s, reason: "车 30 s 没有前进" };
    }
  }
  return { ok: false, state: null, reason: "timeout: 420 s 内没有跑完" };
}

function compareActions(browserActions) {
  if (!comparePath) return null;
  const headless = JSON.parse(fs.readFileSync(path.resolve(ROOT, comparePath), "utf8"));
  const reference = headless.actions;
  const n = Math.min(browserActions.length, reference.length);
  let differing = 0;
  let firstDifference = null;
  for (let i = 0; i < n; i += 1) {
    if (browserActions[i].join() !== reference[i].join()) {
      differing += 1;
      if (firstDifference === null) firstDifference = i;
    }
  }
  return {
    file: comparePath, browserActions: browserActions.length,
    headlessActions: reference.length, compared: n, differing, firstDifference,
    headlessFinishTimeMs: headless.finishTimeMs ?? null,
  };
}

async function cleanup(targetId) {
  const result = await evalJson(targetId, CLEANUP_JS).catch((e) => ({ error: String(e) }));
  return result;
}

async function main() {
  const summary = {
    checkpoint, mode, decisionMs, startedAt: new Date().toISOString(), stages,
    result: null, compare: null, cleanup: null, error: null,
  };
  let targetId = null;
  try {
    let mark = Date.now();
    const policyPath = path.join(tmpDir, "policy.json");
    const providerPath = path.join(tmpDir, "provider.json");
    run(PYTHON, [path.join("tools", "live-browser", "export-policy.py"), checkpoint, policyPath]);
    run("node", ["--import", "./env/register-raw.mjs", "--import", "tsx",
      path.join("tools", "live-browser", "export-provider.mjs"), providerPath]);
    const template = mode === "deterministic"
      ? "policy-page.deterministic.template.js" : "policy-page.template.js";
    const pageScript = path.join(tmpDir, "page.js");
    run("node", [path.join("tools", "live-browser", "build.mjs"),
      path.join("tools", "live-browser", template), policyPath, providerPath, pageScript],
    { KART_DECISION_MS: String(decisionMs) });
    stages.exportBuildSec = (Date.now() - mark) / 1000;
    log(`导出与组装完成（${stages.exportBuildSec.toFixed(1)}s，${mode}，${decisionMs}ms）`);

    mark = Date.now();
    const tab = await findGameTab();
    targetId = tab.targetId;
    const state0 = await ensureReady(targetId);
    let state = state0;
    stages.readySec = (Date.now() - mark) / 1000;
    log(`计时赛 READY（${stages.readySec.toFixed(1)}s，赛道 ${state.track}）`);
    if (trackOverride && state.track !== trackOverride) {
      log(`切换赛道 ${state.track} -> ${trackOverride}`);
      const selected = await selectTrack(targetId, trackOverride);
      state = (await readState(targetId)) ?? state;
      log(`已选赛道 ${selected.trackId}（ready=${state.track}）`);
    }

    // The policy script's last line reads app.session.physics, which does not
    // exist before the race, so the proxy reports "Uncaught"; the hooks are
    // installed by then. Verify instead of trusting the return value.
    await injectFile(targetId, pageScript);
    await injectFile(targetId, path.join(HERE, "action-overlay.js"));
    const installed = await evalJson(targetId, POLICY_CHECK_JS);
    if (!installed.policy || !installed.overlay) {
      throw new Error(`注入失败: ${JSON.stringify(installed)}`);
    }
    log("策略与按键浮层已注入");

    if (noStart) {
      log("--no-start：跳过比赛");
    } else if (mode === "deterministic") {
      const armed = await injectFile(targetId, path.join(HERE, "deterministic-run.js"));
      if (armed.value !== "det-run-armed") {
        throw new Error(`确定性驱动没有就绪: ${JSON.stringify(armed)}`);
      }
      log("确定性驱动已启动");
      const outcome = await pollRace(targetId);
      const detail = JSON.parse((await proxyEval(targetId, DET_RESULT_JS)).value);
      summary.result = {
        finishMs: detail.finishMs, decisions: detail.decisions, slot: detail.slot,
        crash: detail.crash, errors: detail.errors, capped: detail.capped,
        wallSec: detail.wallSec, reason: outcome.reason ?? null,
      };
      summary.compare = detail.actions ? compareActions(detail.actions) : null;
      if (!outcome.ok) throw new Error(outcome.reason ?? "比赛没有完成");
    } else {
      const started = await evalJson(targetId, START_REALTIME_JS);
      if (!started.started) throw new Error("实时跑法没有找到 READY 按钮");
      log("实时比赛已启动");
      const outcome = await pollRace(targetId);
      summary.result = {
        finishMs: outcome.state?.finishMs ?? null, decisions: outcome.state?.ticks ?? null,
        slot: outcome.state?.slot ?? null,
        crash: outcome.state ? { crashCount: outcome.state.crash, boosterCount: outcome.state.boosters } : null,
        errors: outcome.state?.errors ?? null, reason: outcome.reason ?? null,
      };
      if (!outcome.ok) throw new Error(outcome.reason ?? "比赛没有完成");
    }
  } catch (error) {
    summary.error = String(error && error.message ? error.message : error);
  } finally {
    if (targetId) summary.cleanup = await cleanup(targetId);
    summary.totalSec = (Date.now() - t0) / 1000;
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, JSON.stringify(summary, null, 1));
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  const r = summary.result;
  console.log("");
  if (summary.error) {
    console.log(`失败: ${summary.error}`);
  } else if (r) {
    const sec = r.finishMs !== null ? `${Math.floor(r.finishMs / 60000)}:${((r.finishMs % 60000) / 1000).toFixed(3).padStart(6, "0")}` : "-";
    console.log(`成绩 ${sec}（${r.finishMs} ms）  决策 ${r.decisions}  slot ${r.slot}  `
      + `撞墙 ${r.crash?.crashCount ?? "?"}  加速 ${r.crash?.boosterCount ?? "?"}`);
    if (summary.compare) {
      const c = summary.compare;
      console.log(`与 ${c.file} 对比: ${c.compared - c.differing}/${c.compared} 个决策相同`
        + (c.firstDifference === null ? "" : `，首个差异在第 ${c.firstDifference} 个`));
    }
  }
  console.log(`用时 ${summary.totalSec.toFixed(1)}s（导出组装 ${(stages.exportBuildSec ?? 0).toFixed(1)}s，`
    + `进 READY ${(stages.readySec ?? 0).toFixed(1)}s），结果写入 ${path.relative(ROOT, outPath)}`);
  process.exit(summary.error ? 1 : 0);
}

process.on("SIGINT", async () => {
  console.error("\n中断：尝试停用策略并移除浮层");
  try {
    const targets = await proxyGet("/targets");
    const game = targets.find((t) => typeof t.url === "string" && t.url.startsWith(GAME_URL));
    if (game) await evalJson(game.targetId, CLEANUP_JS);
  } catch (error) { /* best effort */ }
  process.exit(130);
});

main();
