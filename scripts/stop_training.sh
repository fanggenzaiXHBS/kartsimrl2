#!/bin/bash
# Stop the overnight pipeline and the dashboard.
set -uo pipefail
cd "$(dirname "$0")/.."
for name in overnight dashboard; do
  if [ -f "logs/$name.pid" ]; then
    pid=$(cat "logs/$name.pid")
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null && echo "stopped $name (pid $pid)"
    fi
    rm -f "logs/$name.pid"
  fi
done
pkill -TERM -f "kartrl.train" 2>/dev/null && echo "stopped kartrl.train" || true
pkill -TERM -f "kartrl.dashboard" 2>/dev/null && echo "stopped kartrl.dashboard" || true
pkill -TERM -f "env/worker.mjs" 2>/dev/null && echo "stopped physics workers" || true
exit 0
