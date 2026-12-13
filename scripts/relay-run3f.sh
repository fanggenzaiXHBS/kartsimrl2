#!/bin/bash
# Relay run 3f (2026-12-11): the recipe that produced 1:37.264, continued.
#
# A/B result that motivates this run: with the de-quantised reward every
# fine-tune degrades (relay3c: 97,316 -> 97,536 at u25, 97,660 at u50), with
# the reward the record policy was trained on (KART_REWARD_ROUTE=1) it does
# not (relay3d: 97,356 at u25, 0 walls). So the 2026-12-10 "reward fix" is
# what pushed the policy off its optimum, and the record run's own recipe is
# the one to continue.
#
# Differences from the record run (stage3-16ms-c10-20261209-2050):
#   * Adam's moments are restored from the checkpoint (default now; a cold
#     Adam kicks a converged policy by ~lr per minibatch in the first update);
#   * lr 1e-5 -> 5e-6 (the record run ended at 8.8e-6);
#   * best.pt is seeded with the starting policy's 8-variant evaluation.
# Everything else is the record run's: default spawns, raw route-distance
# reward, 4 workers x 4 envs x 1024, entropy 0.002 -> 0.001.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:-relay3f-record-recipe-$(date +%Y%m%d-%H%M)}"
HOURS="${2:-2.5}"

KART_REWARD_ROUTE=1 \
PYTHONPATH="$PWD/python" .venv/bin/python -u -m kartrl.train \
  --stage 3 --hours "$HOURS" --decision-ms 16 --time-cost-per-second 10 \
  --workers 4 --envs-per-worker 4 --rollout 1024 \
  --gamma 0.9975 --gae-lambda 0.975 --lr 1e-5 --lr-end 5e-6 \
  --entropy 0.002 --entropy-end 0.001 --actor-hidden 512 \
  --eval-every-updates 25 --eval-episodes 8 --checkpoint-every 25 \
  --run-dir "runs/$NAME" --init runs/stage3-16ms-c10-20261209-2050/best.pt
