#!/bin/bash
# Relay run 8 (2026-12-11): hill-climb on the corrected environment, two variants.
#
# Changes against relay6 (the only fine-tune that ever gained: 97,243 -> 97,152):
#   - env: no more false "off-track" terminations at the route compression gaps
#     (s 1362 / 2132 / 2390). Off-nominal trajectories used to be killed there
#     with a -50 failure reward; a relay5a poor window (1350:1650) sat on one.
#   - env: KART_SPAWN_START_SLOT now reaches the training spawns (slot 0, the
#     benchmark slot, was never trained before).
#   - trainer: episode telemetry, accept / rollback events, plateau status.
#   - 8 envs x 4096 rollout keeps the 32k-step batch of relay6 while two runs
#     share the machine.
#
# mode climb   : relay6 spawns (speed profile, half from the start line), 25-update segments.
# mode poorcur : relay5a poor-gas curriculum (70 % mid-track spawns with nothing),
#                10-update segments.
#
# Both: clean 8-variant evaluation (episode 0 is the benchmark race), --rollback,
# start from runs/relay6b-climb-20261211/best.pt (1:37.104).
#
# usage: scripts/relay-run8.sh <climb|poorcur> <run-name> <hours> <seed>
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="$1"; NAME="$2"; HOURS="$3"; SEED="$4"

case "$MODE" in
  climb)
    SEGMENT=25
    SPAWN_ENV=(
      KART_SPAWN_POOR_FRAC=0.5
      KART_SPAWN_START_FRAC=0.5
    )
    ;;
  poorcur)
    SEGMENT=10
    SPAWN_ENV=(
      KART_SPAWN_POOR_FRAC=0.7
      KART_SPAWN_POOR_BIAS="100:400,700:800,900:1100,1150:1250,1350:1650,1650:1810,1850:2100,2100:2300,2400:2600,2800:2850,2900:3200,3300:3460"
      KART_SPAWN_START_FRAC=0.3
    )
    ;;
  *)
    echo "usage: $0 <climb|poorcur> <run-name> <hours> <seed>" >&2
    exit 2
    ;;
esac

env KART_REWARD_ROUTE=1 \
    KART_SPAWN_SPEED_PROFILE="$PWD/data/speed-profile-16ms.json" \
    KART_SPAWN_SPEED_SIGMA=3 \
    KART_SPAWN_START_SLOT=random \
    KART_SPAWN_LANE_SPREAD=0.5 \
    KART_SPAWN_NITRO_P1=0.25 \
    KART_SPAWN_NITRO_P2=0.1 \
    "${SPAWN_ENV[@]}" \
    PYTHONPATH="$PWD/python" .venv/bin/python -u -m kartrl.train \
  --stage 3 --hours "$HOURS" --decision-ms 16 --time-cost-per-second 10 --seed "$SEED" \
  --workers 2 --envs-per-worker 4 --rollout 4096 --threads 1 \
  --gamma 0.9975 --gae-lambda 0.975 --lr 4e-6 --lr-end 2e-6 \
  --entropy 0.002 --entropy-end 0.001 --actor-hidden 512 \
  --eval-every-updates "$SEGMENT" --eval-episodes 8 --checkpoint-every 25 \
  --rollback --rollback-margin 0.05 \
  --run-dir "runs/$NAME" --init runs/relay6b-climb-20261211/best.pt
