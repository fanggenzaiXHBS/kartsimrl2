#!/bin/bash
# Relay run 4 (2026-12-11): no-lift practice under the record's own reward.
#
# What the 1:37.2 policy is missing: it corners by lifting the throttle, which
# cancels the running nitro / dual (10 cancels per race, 9.7 s of dual lost)
# and leaves it in grip for 11-13 s per race. Holding the throttle through a
# corner needs steering the policy has never practised: the kart keeps its
# drive force and has to be turned on thrust.
#
# relay4a: whenever the policy wants to lift while a booster is running, the
#   throttle is held down for 8-64 decisions (`--explore-mode nolift`). The
#   steering and drift heads stay on-policy and learn to get round; the forced
#   throttle head gets weight 0.02 -> 0.3, so the deterministic policy only
#   adopts no-lift once the steering supports it.
# relay4b: identical except for the explorer and the seed (control).
#
# Everything else is relay3d, the only configuration that did not degrade:
# raw route-distance reward (KART_REWARD_ROUTE=1), half of the episodes from
# the start line on a random grid slot, narrow mid-track spawn band,
# 32k steps per update, lr 4e-6 -> 2e-6.
#
# usage: scripts/relay-run4.sh <run-name> <hours> <seed> [extra kartrl.train args...]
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
  --run-dir "runs/$NAME" --init runs/relay3d-oldreward-20261211/best.pt "$@"
