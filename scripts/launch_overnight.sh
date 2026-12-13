#!/bin/bash
# Detach the overnight pipeline (double fork + setsid) so it survives the shell.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
python3 - "$ROOT" <<'PY'
import os, subprocess, sys, time
root = sys.argv[1]
log = os.path.join(root, "logs", "overnight.log")
os.makedirs(os.path.dirname(log), exist_ok=True)
if os.fork() != 0:
    sys.exit(0)
os.setsid()
if os.fork() != 0:
    os._exit(0)
with open(log, "ab") as handle:
    subprocess.Popen(["bash", "scripts/run_overnight.sh"], cwd=root,
                     stdin=subprocess.DEVNULL, stdout=handle, stderr=handle,
                     close_fds=True)
os._exit(0)
PY
sleep 2
echo "launched; see logs/overnight.log"
