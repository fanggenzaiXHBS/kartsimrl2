# Final best policy (fixed env, 2026-12-07)

## Artifacts

- Checkpoint: `runs/finetune-fixed-env-20261207/best.pt`
- Export: `exports/best_s2_01m41s92.ksv`
- Action log: `exports/best_s2_01m41s92.actions.json`

## Results

- Trainer 32 ms decision label: **101920 ms (1:41.920)**
- Browser deterministic closed loop: **101888 ms (1:41.888)**, two laps
- 3185 decisions/actions
- Collision: **1** (`crashCount` / trainer `wallTicks = 1`)
- Nitro: **25**
- Errors: 0

Two consecutive browser runs produced the same result:

| Run | Finish | Decisions | Collision | Nitro |
|-----|--------|-----------|-----------|-------|
| 1 | 101888 ms | 3185 | 1 | 25 |
| 2 | 101888 ms | 3185 | 1 | 25 |

Both browser action logs match `exports/best_s2_01m41s92.actions.json` 3185/3185,
with `firstDiff = null`.

## Context

- Fixed-env warm-start baseline: 104576 ms (1:44.576).
- The old 1:42.336 was produced before the env fixes and is invalid.
- The 32 ms difference between the browser finish (101888) and the trainer label
  (101920) is the decision-boundary label, not a trajectory difference.

## Reproduce

Build the browser page from the checkpoint and provider JSON with
`tools/live-browser/build.mjs`, then inject the page, `action-overlay.js`, and
`deterministic-run.js` at the time-attack Ready screen. See
`新手启动提示词范式.md` sections 6.13 and 6.14 for the full parity checklist.
