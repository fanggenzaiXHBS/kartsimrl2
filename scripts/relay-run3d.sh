#!/bin/bash
# Relay run 3d (2026-12-11): same as 3c but with the reward the record policy was
# trained on (KART_REWARD_ROUTE=1: raw route distance, no de-quantisation).
# Every fine-tune since the 2026-12-10 relay used the de-quantised reward and
# every one of them degraded; this A/B isolates the reward.
#
# Measured before this run:
#   * mid-track spawns cannot restore a running booster or a drift, so 75% of
#     the training episodes were off-distribution for a race (85% boost uptime);
#   * training start spawns were slot 0 only while the evaluation perturbs the
#     grid slot: relay3b (25% start spawns, poor spawns at s 20-260) lost three
#     slot-1 variants to DNFs within 100 updates;
#   * relay3a (forced drift taps in poor states) and relay3b (low-noise with
#     poor windows) both degraded; the policy is a sharp optimum.
# Same low-noise optimiser and the same spawn distribution as 3c.
# moves the spawn distribution towards the race: half of the episodes start
# from the line on a random grid slot, rollouts are 32.8 s long so those
# episodes cover the first half of the race, and the mid-track band is
# narrower (lane spread 0.5, speed sigma 3 m/s).
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:-relay3d-oldreward-$(date +%Y%m%d-%H%M)}"
HOURS="${2:-2.5}"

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
  --stage 3 --hours "$HOURS" --decision-ms 16 --time-cost-per-second 10 \
  --workers 4 --envs-per-worker 4 --rollout 2048 \
  --gamma 0.9975 --gae-lambda 0.975 --lr 4e-6 --lr-end 2e-6 \
  --entropy 0.002 --entropy-end 0.001 --actor-hidden 512 \
  --eval-every-updates 25 --eval-episodes 8 --checkpoint-every 25 \
  --run-dir "runs/$NAME" --init runs/stage3-16ms-c10-20261209-2050/best.pt
