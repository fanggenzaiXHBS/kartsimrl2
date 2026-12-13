#!/bin/bash
# 5-minute end-to-end smoke: train, resume, checkpoint, eval plumbing.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python"
export PYTHONUNBUFFERED=1
DECISION_MS="${DECISION_MS:-${KART_DECISION_MS:-32}}"
if [ "$DECISION_MS" != "16" ] && [ "$DECISION_MS" != "32" ]; then
  echo "KART_DECISION_MS must be 16 or 32" >&2
  exit 2
fi
export KART_DECISION_MS="$DECISION_MS"
PY="$PWD/.venv/bin/python"
RUN=runs/smoke-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUN"

echo "== stage 1 smoke (train + eval, ${DECISION_MS}ms decisions) =="
"$PY" -m kartrl.train --stage 1 --hours 0.06 --workers 2 --envs-per-worker 3 \
  --decision-ms "$DECISION_MS" \
  --rollout 128 --threads 1 --device cpu --eval-interval 45 --eval-episodes 1 \
  --checkpoint-every 5 --run-dir "$RUN/stage1"
echo "== resume smoke =="
"$PY" -m kartrl.train --stage 1 --hours 0.07 --workers 1 --envs-per-worker 2 \
  --decision-ms "$DECISION_MS" \
  --rollout 64 --threads 1 --device cpu --no-eval \
  --run-dir "$RUN/stage1" --resume "$RUN/stage1/ckpt.pt"
echo "== stage 2 init smoke =="
"$PY" -m kartrl.train --stage 2 --hours 0.03 --workers 1 --envs-per-worker 2 \
  --decision-ms "$DECISION_MS" \
  --rollout 64 --threads 1 --device cpu --no-eval --max-updates 3 \
  --run-dir "$RUN/stage2" --init "$RUN/stage1/ckpt.pt"
echo "== ksv export/replay smoke =="
if [ "$DECISION_MS" = "16" ]; then
  ACTIONS=data/gate1/autopilot-actions-16ms.json
else
  ACTIONS=data/gate1/autopilot-actions.json
fi
if [ ! -f "$ACTIONS" ]; then
  node --import ./env/register-raw.mjs --import tsx tools/autopilot.mjs \
    --episodes 1 --out "$ACTIONS"
fi
KSV="$RUN/smoke.ksv"
if ! node --import ./env/register-raw.mjs --import tsx tools/export-ksv.mjs \
    "$ACTIONS" "$KSV"; then
  echo "smoke: ksv export failed" >&2
  exit 1
fi
if ! node --import ./env/register-raw.mjs --import tsx tools/gate1.mjs \
    "$ACTIONS" "$KSV"; then
  echo "smoke: ksv replay validation failed" >&2
  exit 1
fi
echo "== smoke ksv: $KSV =="
echo "== done: $RUN =="
tail -n 2 "$RUN/stage1/metrics.jsonl"
