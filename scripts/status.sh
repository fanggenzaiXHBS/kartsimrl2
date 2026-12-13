#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/.."
echo "run: $(cat runs/current-run.txt 2>/dev/null || echo none)"
if [ -f runs/latest.json ]; then
  python3 -c 'import json;d=json.load(open("runs/latest.json"));print("latest:",d["runDir"])'
fi
tail -n 3 logs/overnight.log 2>/dev/null || true
curl -s http://127.0.0.1:8791/status.json | head -20 || true
