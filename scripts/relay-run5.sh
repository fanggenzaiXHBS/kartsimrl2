#!/bin/bash
# Relay run 5 (2026-12-11): teach the mini-boost chain outside the start line.
#
# Finding: the 0.5 s mini boost (physicsState 2, accel x1.534 x 2.18 = x3.34,
# stronger than nitro x1.86 and dual x1.99) opens whenever a slide ends for one
# 4 ms substep (driftLifecycleB50) and the throttle is lifted + pressed. The
# policy already chains 6 minis in a second at the race start, where it has no
# booster, but in the other resource-poor stretches (s 1450-1900, 2950-3200
# ...) it takes 0-1 mini and just decays to the grip top speed.
#
# relay5a: curriculum only. 70% of the mid-track spawns carry no nitro, no
#   gauge and no instant, inside the windows where the policy is (or is about
#   to be) resource-poor, so PPO gets dense reward signal for farming minis
#   and gauge there. Start-line episodes keep the full-race distribution.
# relay5b: same curriculum plus a forced tap-slide practice in poor states.
#
# Everything else is relay4b, the only configuration that did not degrade:
# raw route-distance reward (KART_REWARD_ROUTE=1), 32k steps per update,
# lr 4e-6 -> 2e-6, speed profile spawns.
#
# usage: scripts/relay-run5.sh <run-name> <hours> <seed> [extra kartrl.train args...]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; HOURS="$2"; SEED="$3"; shift 3

KART_REWARD_ROUTE=1 \
KART_SPAWN_SPEED_PROFILE="$PWD/data/speed-profile-16ms.json" \
KART_SPAWN_SPEED_SIGMA=3 \
KART_SPAWN_POOR_FRAC=0.7 \
KART_SPAWN_POOR_BIAS="100:400,700:800,900:1100,1150:1250,1350:1650,1650:1810,1850:2100,2100:2300,2400:2600,2800:2850,2900:3200,3300:3460" \
KART_SPAWN_START_FRAC=0.3 \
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
  --run-dir "runs/$NAME" --init runs/relay4b-control-20261211/best.pt "$@"
