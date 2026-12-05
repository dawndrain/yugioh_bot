#!/bin/bash
# Mirror the light files of a remote run (metrics, evals, game logs, loop
# log) into runs/<name>/ locally, then rebuild the dashboard page.
# Usage: bash nn/cloud/pull_run.sh <ssh_host> <ssh_port> <run_name>
set -euo pipefail
HOST=$1; PORT=$2; RUN=$3
mkdir -p "runs/$RUN"
rsync -az -e "ssh -p $PORT -o StrictHostKeyChecking=no" \
  --include='*/' --include='metrics.jsonl' --include='loop.log' \
  --include='latest.txt' --include='eval/*.json' --include='games.jsonl' --include='replays/*.json' \
  --exclude='*' "root@$HOST:/root/yugioh_bot/runs/$RUN/" "runs/$RUN/"
python3 nn/viewer/build_dashboard.py --run "runs/$RUN" --out "runs/$RUN/dashboard.html" ${MARKS:-}
