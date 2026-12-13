#!/bin/bash
# Eight perturbed-start variants of one exported policy, one process per variant.
# Prints one JSON line: {"policy", "finished", "meanMs", "walls", "times"} where
# times[0] is the benchmark configuration (slot 0, no forced steering).
#
# usage: tools/eval-variants.sh <policy.json> [perturb-steps, e.g. 5,6]
set -euo pipefail
cd "$(dirname "$0")/.."
POLICY="$1"; PERTURB="${2:-3,4}"
export KART_DECISION_MS=16 KART_PERTURB_STEPS="$PERTURB"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
for i in 0 1 2 3 4 5 6 7; do
  node --import ./env/register-raw.mjs --import tsx tools/overlay-eval.mjs "$POLICY" none --only "$i" \
    > "$TMP/$i.json" 2> "$TMP/$i.err" &
done
wait
.venv/bin/python - "$POLICY" "$TMP" <<'PY'
import json, sys, glob
policy, tmp = sys.argv[1], sys.argv[2]
rows = []
for path in sorted(glob.glob(f"{tmp}/*.json")):
    with open(path) as handle:
        rows.append(json.loads(handle.read().strip().splitlines()[-1]))
times = [row["times"][0] if row["times"] else None for row in rows]
scored = [t if t is not None else 240000 for t in times]
print(json.dumps({"policy": policy, "finished": sum(t is not None for t in times), "n": len(times),
                  "meanMs": round(sum(scored) / max(1, len(scored)), 1),
                  "walls": sum(row["walls"] for row in rows), "times": times}))
PY
