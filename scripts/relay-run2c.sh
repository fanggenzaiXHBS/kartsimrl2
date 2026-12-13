#!/bin/bash
# Relay run 2c (2026-12-10): 2a + the four extra run-state columns (KART_OBS_EXTRA=1).
#
# The 1:37.264 policy wastes 38% of its drift charge in long corners (it keeps
# drifting with a full gauge). Spawning 40% of the mid-track episodes 50-90 m
# before each long corner with an almost full gauge puts on-policy samples
# exactly where the release/re-drift decision is made; the policy's own
# sampling (drift head entropy ~0.03) is the exploration.
# KART_OBS_EXTRA=1 adds dual-booster remaining time, mini-boost remaining time,
# drift charge above the cap and the charge-window flag as zero-initialised
# columns: in these spawns a nitro is earned and burnt inside the corner, so
# drifts end during the dual phase, which the 88-wide observation cannot see.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:-relay2c-corners-extra-$(date +%Y%m%d-%H%M)}"
HOURS="${2:-6}"
KART_OBS_EXTRA=1 \
KART_SPAWN_SPEED_PROFILE="$PWD/data/speed-profile-16ms.json" \
KART_SPAWN_SPEED_SIGMA=6 \
KART_SPAWN_BIAS="370:440,680:745,1020:1080,1150:1225,2350:2420,2490:2558,2790:2848,3080:3159" \
KART_SPAWN_BIAS_FRAC=0.4 \
KART_SPAWN_BIAS_GAUGE="0.8:1" \
KART_SPAWN_BIAS_NITRO="0:1" \
KART_SPAWN_BIAS_INSTANT="0:0.5" \
KART_SPAWN_POOR_FRAC=0.2 \
KART_SPAWN_NITRO_P1=0.25 \
KART_SPAWN_NITRO_P2=0.1 \
PYTHONPATH="$PWD/python" .venv/bin/python -m kartrl.train \
  --stage 3 --hours "$HOURS" --decision-ms 16 --time-cost-per-second 10 \
  --workers 4 --envs-per-worker 4 --rollout 1024 \
  --gamma 0.9975 --gae-lambda 0.975 --lr 1e-5 --lr-end 5e-6 \
  --entropy 0.002 --entropy-end 0.001 --actor-hidden 512 \
  --eval-every-updates 100 --eval-episodes 8 --checkpoint-every 50 \
  --run-dir "runs/$NAME" --init runs/stage3-16ms-c10-20261209-2050/best.pt
