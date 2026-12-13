#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
NATIVE="${KARTSIM_NATIVE:-$PWD/../KartSim}"
if [ ! -d "$NATIVE/client/src" ]; then
  echo "KartSim checkout not found at $NATIVE (set KARTSIM_NATIVE)" >&2
  exit 1
fi
ln -sfn "$NATIVE/mirror" mirror
ln -sfn "$NATIVE/client/node_modules" node_modules
echo "linked mirror and node_modules -> $NATIVE"
