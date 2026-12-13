#!/bin/bash
# Relay run 3 (2026-12-11): low-noise fine-tune + drift/throttle exploration.
#
# Why: the 2026-12-10 relay runs (16k steps/update, lr 1e-5) all drifted from
# 97.3 s to 98-99.8 s. Two causes were measured:
#   * gradient noise: 2-7 finished episodes per update, so Adam's ~lr-sized
#     step is a random walk at a converged optimum -> 4x batch, lr 4e-6 -> 2e-6;
#   * no exploration where the time is: the throttle head (entropy 0.0002) and
#     the drift head (0.016) are constant, so "slide to earn gauge while the
#     booster inventory is empty" can never be discovered. A per-head entropy
#     multiplier re-opens those two heads where the advantage is indifferent.
# Curriculum: half of the mid-track spawns start with no nitro/gauge/exceed in
# the two places where the 1:37.264 race spends ~11 s in grip without a booster
# (s 20-260 after the start, s 2100-2500).
#
# usage: scripts/relay-run3.sh <run-name> <hours> <entropy-head-scale> [extra kartrl.train args...]
#   scripts/relay-run3.sh relay3b 4 1,1,1,1,1       # low-noise control
#   scripts/relay-run3.sh relay3a 4 1,1,1,1,1 --explore-envs 32 --explore-eps 0.03 \
#       --explore-hold 2,3,4,6,8 --explore-mode slide --explore-where poor
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; HOURS="$2"; HEAD_SCALE="$3"; shift 3

KART_SPAWN_SPEED_PROFILE="$PWD/data/speed-profile-16ms.json" \
KART_SPAWN_SPEED_SIGMA=6 \
KART_SPAWN_POOR_BIAS="20:260,2100:2500" \
KART_SPAWN_POOR_FRAC=0.5 \
KART_SPAWN_NITRO_P1=0.25 \
KART_SPAWN_NITRO_P2=0.1 \
PYTHONPATH="$PWD/python" .venv/bin/python -u -m kartrl.train \
  --stage 3 --hours "$HOURS" --decision-ms 16 --time-cost-per-second 10 \
  --workers 4 --envs-per-worker 8 --rollout 1024 \
  --gamma 0.9975 --gae-lambda 0.975 --lr 4e-6 --lr-end 2e-6 \
  --entropy 0.002 --entropy-end 0.001 --entropy-head-scale "$HEAD_SCALE" \
  --actor-hidden 512 \
  --eval-every-updates 50 --eval-episodes 8 --checkpoint-every 25 \
  --run-dir "runs/$NAME" --init runs/stage3-16ms-c10-20261209-2050/best.pt "$@"
