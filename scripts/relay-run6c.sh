#!/bin/bash
# Relay run 6c (2026-12-11): same rollback hill-climb as relay-run6.sh, but
# from the relay6b best (97,152 ms on the 8-variant mean) and with 16
# evaluation episodes: the eight start perturbations run twice, the second
# time with the forced steering at decisions 5/6 instead of 3/4.
#
# usage: scripts/relay-run6c.sh <run-name> <hours> <seed> [extra kartrl.train args...]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; HOURS="$2"; SEED="$3"; shift 3
exec bash scripts/relay-run6.sh "$NAME" "$HOURS" "$SEED" --eval-episodes 16 \
  --init runs/relay6b-climb-20261211/best.pt "$@"
