#!/bin/bash
# Relay run 10 (2026-12-11): align the training objective with what is measured.
#
# What the runs since relay6b showed (82 ten-update segments, all rejected):
# every segment lands 60-250 ms worse on the 8-variant mean, whatever the
# spawn mix (50 % / 70 % poor-gas mid-track) or the sampling temperature
# (1.0 / 0.5). The per-update cost is about +15 ms and scales with the number
# of updates, so the PPO gradient on the training distribution is not just
# uninformative for the benchmark, it moves away from it.
#
# This run removes the largest known difference between the two: mid-track
# spawns. KART_SPAWN_START_FRAC=1 makes every training episode a full race
# from the start line (slot 0/1 at random, the same slots the 8-variant
# evaluation uses). Everything else is the relay8 hill-climb.
#
# usage: scripts/relay-run10.sh <run-name> <hours> <seed> [temperature] [segment] [lr] [lr-end] [lr-sign]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; HOURS="$2"; SEED="$3"; TEMP="${4:-1.0}"; SEGMENT="${5:-10}"
LR="${6:-4e-6}"; LR_END="${7:-2e-6}"; LR_SIGN="${8:-1}"

env KART_REWARD_ROUTE=1 \
    KART_SPAWN_START_FRAC=1 \
    KART_SPAWN_START_SLOT=random \
    PYTHONPATH="$PWD/python" .venv/bin/python -u -m kartrl.train \
  --stage 3 --hours "$HOURS" --decision-ms 16 --time-cost-per-second 10 --seed "$SEED" \
  --workers 2 --envs-per-worker 4 --rollout 4096 --threads 1 \
  --gamma 0.9975 --gae-lambda 0.975 --lr="$LR" --lr-end="$LR_END" --lr-sign "$LR_SIGN" \
  --entropy 0.002 --entropy-end 0.001 --actor-hidden 512 \
  --logit-temperature "$TEMP" \
  --eval-every-updates "$SEGMENT" --eval-episodes 8 --checkpoint-every 25 \
  --rollback --rollback-margin 0.05 \
  --run-dir "runs/$NAME" --init runs/relay6b-climb-20261211/best.pt
