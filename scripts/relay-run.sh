#!/bin/bash
# Relay runs (2026-12-10): 16 ms, from the 1:37.264 best.
#
# Common to every relay run (see docs/record-chase-playbook.md "接力"):
#   * de-quantised result-only reward (route distance + road covered in the
#     route-compression gaps, averaged over a causal 200 ms window);
#   * spawn curriculum: speed from our own telemetry's speed profile, half of
#     the mid-track spawns with no nitro / gauge / exceed at all;
#   * evaluation = 8 full races with a tiny launch perturbation; best.pt is
#     promoted on their mean, not on one trajectory;
#   * lr 1e-5 -> 5e-6: a control at 3e-5 without exploration drifted from
#     97.3 s to 99.8 s with a DNF in 200 updates.
#
# usage: scripts/relay-run.sh <run-name> <hours> [extra kartrl.train args...]
#   scripts/relay-run.sh relay1a 6 --explore-envs 6 --explore-eps 0.05 \
#       --explore-hold 4,8,16,32 --explore-weight 0.3 --explore-mode mixed
#   scripts/relay-run.sh relay1-control 6        # no exploration
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; HOURS="$2"; shift 2

KART_SPAWN_SPEED_PROFILE="$PWD/data/speed-profile-16ms.json" \
KART_SPAWN_SPEED_SIGMA=6 \
KART_SPAWN_POOR_FRAC=0.5 \
KART_SPAWN_NITRO_P1=0.25 \
KART_SPAWN_NITRO_P2=0.1 \
PYTHONPATH="$PWD/python" .venv/bin/python -m kartrl.train \
  --stage 3 --hours "$HOURS" --decision-ms 16 --time-cost-per-second 10 \
  --workers 4 --envs-per-worker 4 --rollout 1024 \
  --gamma 0.9975 --gae-lambda 0.975 --lr 1e-5 --lr-end 5e-6 \
  --entropy 0.002 --entropy-end 0.001 --actor-hidden 512 \
  --eval-every-updates 100 --eval-episodes 8 --checkpoint-every 50 \
  --run-dir "runs/$NAME" --init runs/stage3-16ms-c10-20261209-2050/best.pt "$@"
