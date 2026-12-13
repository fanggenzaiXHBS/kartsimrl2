#!/bin/bash
# Relay run 9 (2026-12-11): the same hill-climb as relay8, but the behaviour
# policy samples from softmax(logits / T) with T < 1.
#
# Why: every evaluation is greedy, while training rolls out a policy that
# samples a non-greedy direction on roughly 4.5 % of decisions (direction-head
# entropy 0.236 nats). Sampled start-line episodes finish around 97.4-97.5 s
# against 97.15 s greedy, so the gradient is spent on being robust to the
# policy's own steering noise instead of on the trajectory that is measured.
# T < 1 leaves the greedy action (and therefore the starting evaluation)
# untouched and only moves the training rollouts closer to it.
#
# usage: scripts/relay-run9.sh <sharp> <run-name> <hours> <seed> [temperature]
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="$1"; NAME="$2"; HOURS="$3"; SEED="$4"; TEMP="${5:-0.5}"

case "$MODE" in
  sharp)
    SEGMENT=10
    SPAWN_ENV=(
      KART_SPAWN_POOR_FRAC=0.5
      KART_SPAWN_POOR_BIAS="100:400,700:800,900:1100,1150:1250,1350:1650,1650:1810,1850:2100,2100:2300,2400:2600,2800:2850,2900:3200,3300:3460"
      KART_SPAWN_START_FRAC=0.5
    )
    ;;
  *)
    echo "usage: $0 <sharp> <run-name> <hours> <seed> [temperature]" >&2
    exit 2
    ;;
esac

env KART_REWARD_ROUTE=1 \
    KART_SPAWN_SPEED_PROFILE="$PWD/data/speed-profile-16ms.json" \
    KART_SPAWN_SPEED_SIGMA=3 \
    KART_SPAWN_START_SLOT=random \
    KART_SPAWN_LANE_SPREAD=0.5 \
    KART_SPAWN_NITRO_P1=0.25 \
    KART_SPAWN_NITRO_P2=0.1 \
    "${SPAWN_ENV[@]}" \
    PYTHONPATH="$PWD/python" .venv/bin/python -u -m kartrl.train \
  --stage 3 --hours "$HOURS" --decision-ms 16 --time-cost-per-second 10 --seed "$SEED" \
  --workers 2 --envs-per-worker 4 --rollout 4096 --threads 1 \
  --gamma 0.9975 --gae-lambda 0.975 --lr 4e-6 --lr-end 2e-6 \
  --entropy 0.002 --entropy-end 0.001 --actor-hidden 512 \
  --logit-temperature "$TEMP" \
  --eval-every-updates "$SEGMENT" --eval-episodes 8 --checkpoint-every 25 \
  --rollback --rollback-margin 0.05 \
  --run-dir "runs/$NAME" --init runs/relay6b-climb-20261211/best.pt
