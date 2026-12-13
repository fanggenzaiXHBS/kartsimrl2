#!/bin/bash
# Relay run 7 (2026-12-11): robustness first, then local improvements.
#
# Why: every local improvement found by the zone search (relay four) is real
# inside its segment and then costs more than it gains over the rest of the
# race, because the policy only works on its one nominal trajectory. Under 3 %
# random key noise the 1:37.104 policy finishes 9 of 16 races (tools/noise-eval.mjs).
# A policy that survives a key press it did not choose has a wide enough basin
# for local gains to add up.
#
# What changes against relay6 (the hill-climb that gave 97,152):
#   - training: sticky random key overrides on every environment (eps 0.03,
#     held 1-3 decisions, weighted like on-policy samples), so PPO sees the
#     states a wrong key press leads to and learns to drive out of them;
#   - evaluation: four clean races (episode 0 is the benchmark race) and eight
#     races under the same kind of noise, seeded per episode so every
#     checkpoint faces the same disturbances. The mean over all twelve is what
#     --rollback keeps; a noisy race that hits a wall is scored by how far it
#     got, and the clean mean may not fall more than 0.10 s behind the best
#     policy.
#
# Everything else is relay6: route-distance reward, 32k steps per update,
# lr 4e-6 -> 2e-6, speed-profile spawns, half of them from the start line.
#
# usage: scripts/relay-run7.sh <run-name> <hours> <seed> [extra kartrl.train args...]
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
  --eval-every-updates 10 --eval-episodes 12 --checkpoint-every 10 \
  --eval-noise 0.03 --eval-noise-episodes 8 \
  --explore-envs 16 --explore-eps 0.03 --explore-hold 1,2,3 \
  --explore-weight 1.0 --explore-mode mixed \
  --rollback --rollback-margin 0.05 \
  --run-dir "runs/$NAME" --init runs/relay6b-climb-20261211/best.pt "$@"
