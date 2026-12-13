#!/bin/bash
# Widen the top-2 logit margin of a policy in place.
#
# The PPO surrogate is switched off (--policy-loss-scale 0) and the margin
# regulariser is on: relu(margin - (top1 - top2))^2 per head. Its gradient only
# lifts the greedy logit and lowers the runner-up, so the greedy action, and
# with it every trajectory, stays exactly where it was; what changes is how
# easily a small weight perturbation can flip a decision.
#
# Why: the 8-variant mean is a needle in parameter space. A random perturbation
# of KL 0.003 costs +165 ms on average (tools/fragility-probe.py) because 0.9 %
# of the direction decisions have a top-2 gap below 0.05 and flip. With a
# margin of 1.0 those decisions cannot be flipped by such a perturbation.
#
# The run never rolls back and never exports: the point is to keep the
# margin-trained policy even if its benchmark time is worse, and measure it.
# The result is runs/<name>/ckpt.pt.
#
# usage: scripts/margin-run.sh <run-name> <updates> <seed> <init> [margin] [coef] [lr] [eval-every]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; UPDATES="$2"; SEED="$3"; INIT="$4"
MARGIN="${5:-1.0}"; COEF="${6:-0.05}"; LR="${7:-4e-6}"; EVAL_EVERY="${8:-5}"

env KART_REWARD_ROUTE=1 \
    KART_SPAWN_START_FRAC=1 \
    KART_SPAWN_START_SLOT=random \
    PYTHONPATH="$PWD/python" .venv/bin/python -u -m kartrl.train \
  --stage 3 --hours 1.0 --decision-ms 16 --time-cost-per-second 10 --seed "$SEED" \
  --workers 2 --envs-per-worker 4 --rollout 4096 --threads 1 \
  --gamma 0.9975 --gae-lambda 0.975 --lr="$LR" --lr-end="$LR" \
  --entropy 0 --entropy-end 0 --actor-hidden 512 \
  --logit-temperature 0.15 --policy-loss-scale 0 \
  --margin "$MARGIN" --margin-coef "$COEF" \
  --eval-every-updates "$EVAL_EVERY" --eval-episodes 8 --checkpoint-every "$EVAL_EVERY" \
  --no-export --max-updates "$UPDATES" \
  --run-dir "runs/$NAME" --init "$INIT"
