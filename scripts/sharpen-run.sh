#!/bin/bash
# Sharpen the logits of a policy in place: the PPO surrogate is switched off
# (--policy-loss-scale 0) and the entropy term is negative, so the only thing
# training the actor is a push to widen the gap between the greedy action and
# the runner-up. The greedy action itself does not change while the gap grows.
#
# Why: the 8-variant mean is a needle in parameter space (a random perturbation
# of KL 0.003 costs +165 ms on average, tools/fragility-probe.py). Decisions
# with a top-2 logit gap below ~0.1 flip under such a perturbation; 0.9 % of the
# direction decisions are that close. Wider gaps make the policy's own
# trajectory, and with it the benchmark, less of a dice roll.
#
# The run never rolls back: the point is to keep the sharpened policy even when
# its benchmark time is worse, and measure it. The result is runs/<name>/ckpt.pt.
#
# usage: scripts/sharpen-run.sh <run-name> <updates> <seed> <init> [entropy] [lr] [eval-every]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; UPDATES="$2"; SEED="$3"; INIT="$4"
ENT="${5:--0.002}"; LR="${6:-4e-6}"; EVAL_EVERY="${7:-5}"

env KART_REWARD_ROUTE=1 \
    KART_SPAWN_START_FRAC=1 \
    KART_SPAWN_START_SLOT=random \
    PYTHONPATH="$PWD/python" .venv/bin/python -u -m kartrl.train \
  --stage 3 --hours 1.0 --decision-ms 16 --time-cost-per-second 10 --seed "$SEED" \
  --workers 2 --envs-per-worker 4 --rollout 4096 --threads 1 \
  --gamma 0.9975 --gae-lambda 0.975 --lr="$LR" --lr-end="$LR" \
  --entropy "$ENT" --entropy-end "$ENT" --actor-hidden 512 \
  --logit-temperature 0.15 --policy-loss-scale 0 \
  --eval-every-updates "$EVAL_EVERY" --eval-episodes 8 --checkpoint-every "$EVAL_EVERY" \
  --no-export --max-updates "$UPDATES" \
  --run-dir "runs/$NAME" --init "$INIT"
