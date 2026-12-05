#!/bin/bash
# Throughput sweep on the box (run with the loop paused): games/min for
# net-guided self-play at several worker counts, in-process vs eval server.
# Usage: bash nn/cloud/sweep_workers.sh runs/r1/models/gen7.pt
set -u
MODEL=$1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p /tmp/sweep
run() {  # label, workers, model-arg
  rm -rf /tmp/sweep/$1
  local t0=$(date +%s)
  python nn/selfplay.py --games 3 --workers $2 --sims 48 --model "$3" --out /tmp/sweep/$1 --flush-games 3 --seed 4242 > /tmp/sweep/$1.log 2>&1
  local dt=$(( $(date +%s) - t0 ))
  local n=$(grep -c "" /tmp/sweep/$1/games.jsonl)
  echo "$1: $n games in ${dt}s = $(python -c "print(round($n*60/$dt,1))") games/min; $(grep -c failed /tmp/sweep/$1.log) failed"
}
python -m ygo.evalserver --model $MODEL --sock /tmp/sweep/eval.sock --metrics --bf16 > /tmp/sweep/evalserver.log 2>&1 &
EV=$!
for i in $(seq 1 60); do python -c "import socket; s=socket.socket(socket.AF_UNIX); s.connect('/tmp/sweep/eval.sock')" 2>/dev/null && break; sleep 1; done
WORKERS=${WORKERS:-"28 16 24 32"}
for w in $WORKERS; do run remote_w$w $w remote:/tmp/sweep/eval.sock; done
kill $EV
grep "evals/s" /tmp/sweep/evalserver.log | tail -3
