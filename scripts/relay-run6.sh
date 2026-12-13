#!/bin/bash
# Relay run 6 (2026-12-11): hill-climb from the relay5a best with rollback.
#
# Every fine-tune so far is a random walk around 97.2-97.3 s that occasionally
# breaks the policy's corner timing (relay3d u125, relay5a u100: 9-27 wall ticks)
# and then spends the rest of its budget recovering. `--rollback` turns that
# into a hill-climb: an evaluation that is more than 0.05 s worse than the best
# 8-variant mean, or has a wall hit or a DNF, reloads best.pt and continues.
#
# Start point: runs/relay5a-poorcur-20261211/best.pt (u50, mean 97,243 ms on
# the trainer's 8 variants, 97,242 ms over 24 variants).
# Spawn / reward / optimiser settings are relay4b, the configuration that did
# not degrade; the poor-heavy curriculum of relay5 is not used.
#
# usage: scripts/relay-run6.sh <run-name> <hours> <seed> [extra kartrl.train args...]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; HOURS="$2"; SEED="$3"; shift 3

KART_REWARD_ROUTE=1 \
KART_SPAWN_SPEED_PROFILE="$PWD/data/speed-profile-16ms.json" \
KART_SPAWN_SPEED_SIGMA=3 \
KART_SPAWN_POOR_FRAC=0.5 \
KART_SPAWN_START_FRAC=0.5 \
KART_SPAWN_START_SLOT=random \
KART_SPAWN_LANE_SPREAD=0.5 \
KART_SPAWN_NITRO_P1=0.25 \
KART_SPAWN_NITRO_P2=0.1 \
PYTHONPATH="$PWD/python" .venv/bin/python -u -m kartrl.train \
  --stage 3 --hours "$HOURS" --decision-ms 16 --time-cost-per-second 10 --seed "$SEED" \
  --workers 4 --envs-per-worker 4 --rollout 2048 \
  --gamma 0.9975 --gae-lambda 0.975 --lr 4e-6 --lr-end 2e-6 \
  --entropy 0.002 --entropy-end 0.001 --actor-hidden 512 \
  --eval-every-updates 25 --eval-episodes 8 --checkpoint-every 25 \
  --rollback --rollback-margin 0.05 \
  --run-dir "runs/$NAME" --init runs/relay5a-poorcur-20261211/best.pt "$@"
