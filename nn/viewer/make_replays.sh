#!/bin/bash
# Record fresh replays with a run's newest net and rebuild the theater page.
# Usage: bash viewer/make_replays.sh <ssh_host> <ssh_port> <run>   (e.g. ssh7.vast.ai 34562 r5)
# Then publish replays/theater.html (or open it locally).
set -euo pipefail
HOST=$1; PORT=$2; RUN=$3
mkdir -p runs/$RUN/models replays
LATEST=$(ssh -p $PORT -o StrictHostKeyChecking=no root@$HOST "ls /root/yugioh_bot/runs/$RUN/models/gen*.pt | sort -V | tail -1" < /dev/null)
rsync -az -e "ssh -p $PORT -o StrictHostKeyChecking=no" "root@$HOST:$LATEST" runs/$RUN/models/ < /dev/null
M=runs/$RUN/models/$(basename $LATEST); G=$(basename $LATEST .pt)
echo "using $M"
.venv/bin/python nn/replay_record.py --p0 gy48:$M --p1 script --deck0 goat_control --deck1 goat_control --seed 21 --out replays/${RUN}_${G}_vs_script.json
.venv/bin/python nn/replay_record.py --p0 gy48:$M --p1 gs48 --deck0 goat_control --deck1 chaos_turbo --seed 22 --out replays/${RUN}_${G}_vs_gs48.json
.venv/bin/python nn/replay_record.py --p0 gy48:$M --p1 gy48:$M --deck0 warrior --deck1 goat_control --seed 23 --out replays/${RUN}_${G}_mirror.json
.venv/bin/python viewer/build_replays.py --out replays/theater.html \
  replays/${RUN}_${G}_vs_script.json "$RUN $G vs script (goat mirror)" "Net-guided Gumbel search, 48 sims, heuristic leaves, against the scripted agent" \
  replays/${RUN}_${G}_vs_gs48.json "$RUN $G vs script-prior search" "Goat control against chaos turbo; both sides search 48 sims" \
  replays/${RUN}_${G}_mirror.json "$RUN $G self-play" "Warrior against goat control, net-guided search on both sides" \
  replays/script_vs_script.json "Script vs script" "Panda burn against goat control, no search: the corpus baseline"
