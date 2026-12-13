#!/bin/bash
# Two-stage overnight PPO training + phone dashboard.
# Launch detached:  bash scripts/launch_overnight.sh
set -o pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
export PYTHONPATH="$ROOT/python"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY="$ROOT/.venv/bin/python"
STAMP=$(date +%Y%m%d-%H%M%S)
BASE=${RUN_BASE:-"$ROOT/runs/overnight-$STAMP"}
mkdir -p "$BASE" logs exports
echo "$BASE" > runs/current-run.txt
echo "$$" > logs/overnight.pid

DECISION_MS=${DECISION_MS:-${KART_DECISION_MS:-32}}
case "$DECISION_MS" in
  16) DEFAULT_ROLLOUT=512; DEFAULT_GAMMA=0.9975; DEFAULT_WORKERS=3; DEFAULT_ENVS=5 ;;
  32) DEFAULT_ROLLOUT=256; DEFAULT_GAMMA=0.995; DEFAULT_WORKERS=4; DEFAULT_ENVS=3 ;;
  *) echo "DECISION_MS must be 16 or 32; got $DECISION_MS" >&2; exit 2 ;;
esac
export KART_DECISION_MS="$DECISION_MS"

STAGE1_HOURS=${STAGE1_HOURS:-1.5}
STAGE2_HOURS=${STAGE2_HOURS:-8}
WORKERS=${WORKERS:-$DEFAULT_WORKERS}
ENVS=${ENVS:-$DEFAULT_ENVS}
ROLLOUT=${ROLLOUT:-$DEFAULT_ROLLOUT}
GAMMA=${GAMMA:-$DEFAULT_GAMMA}
GAE_LAMBDA=${GAE_LAMBDA:-0.95}
STAGE1_LR=${STAGE1_LR:-3e-4}
STAGE1_LR_END=${STAGE1_LR_END:-1e-4}
STAGE1_ENTROPY=${STAGE1_ENTROPY:-0.01}
STAGE1_ENTROPY_END=${STAGE1_ENTROPY_END:-0.005}
STAGE2_LR=${STAGE2_LR:-1e-4}
STAGE2_LR_END=${STAGE2_LR_END:-3e-5}
STAGE2_ENTROPY=${STAGE2_ENTROPY:-0.005}
STAGE2_ENTROPY_END=${STAGE2_ENTROPY_END:-0.003}
EVAL_INTERVAL=${EVAL_INTERVAL:-480}
DASHBOARD_PORT=${DASHBOARD_PORT:-8791}

log() { echo "[overnight $(date '+%H:%M:%S')] $*"; }

# ---------------------------------------------------------------- dashboard
if [ -f logs/dashboard.pid ] && kill -0 "$(cat logs/dashboard.pid)" 2>/dev/null; then
  log "dashboard already running pid $(cat logs/dashboard.pid)"
else
  nohup "$PY" -m kartrl.dashboard --port "$DASHBOARD_PORT" \
    >> logs/dashboard.log 2>&1 &
  echo $! > logs/dashboard.pid
  log "dashboard pid $(cat logs/dashboard.pid) on port $DASHBOARD_PORT"
fi

# ------------------------------------------------------------------ stage 1
RUN1="$BASE/stage1"
mkdir -p "$RUN1"
RESUME1=""
[ -f "$RUN1/ckpt.pt" ] && RESUME1="--resume $RUN1/ckpt.pt"
log "stage 1 start: ${STAGE1_HOURS}h ${DECISION_MS}ms ${RESUME1:-fresh}"
"$PY" -m kartrl.train --stage 1 --hours "$STAGE1_HOURS" --decision-ms "$DECISION_MS" \
  --workers "$WORKERS" --envs-per-worker "$ENVS" --rollout "$ROLLOUT" \
  --gamma "$GAMMA" --gae-lambda "$GAE_LAMBDA" \
  --lr "$STAGE1_LR" --lr-end "$STAGE1_LR_END" \
  --entropy "$STAGE1_ENTROPY" --entropy-end "$STAGE1_ENTROPY_END" \
  --threads 1 --device cpu --eval-interval "$EVAL_INTERVAL" --checkpoint-every 50 \
  --run-dir "$RUN1" $RESUME1 >> "$BASE/stage1.log" 2>&1
STAGE1_RC=$?
log "stage 1 exited rc=$STAGE1_RC"

# ------------------------------------------------------------------ stage 2
RUN2="$BASE/stage2"
mkdir -p "$RUN2"
INIT=""
RESUME2=""
if [ -f "$RUN2/ckpt.pt" ]; then
  RESUME2="--resume $RUN2/ckpt.pt"
else
  if [ -f "$RUN1/best.pt" ]; then
    INIT="--init $RUN1/best.pt"
  elif [ -f "$RUN1/ckpt.pt" ]; then
    INIT="--init $RUN1/ckpt.pt"
  fi
fi
log "stage 2 start: ${STAGE2_HOURS}h ${DECISION_MS}ms init=${INIT:-none} resume=${RESUME2:-none}"
"$PY" -m kartrl.train --stage 2 --hours "$STAGE2_HOURS" --decision-ms "$DECISION_MS" \
  --workers "$WORKERS" --envs-per-worker "$ENVS" --rollout "$ROLLOUT" \
  --gamma "$GAMMA" --gae-lambda "$GAE_LAMBDA" \
  --lr "$STAGE2_LR" --lr-end "$STAGE2_LR_END" \
  --entropy "$STAGE2_ENTROPY" --entropy-end "$STAGE2_ENTROPY_END" \
  --threads 1 --device cpu --eval-interval "$EVAL_INTERVAL" --checkpoint-every 50 \
  --run-dir "$RUN2" $INIT $RESUME2 >> "$BASE/stage2.log" 2>&1
log "stage 2 exited rc=$?"
log "done. run dir: $BASE"
