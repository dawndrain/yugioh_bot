#!/bin/bash
# Fresh run with the fixed pipeline: base corpus in the window, GPU eval
# server, chosen worker count. Usage on the box:
#   INIT=models/sl_gs48_mix.pt BASE=data_search_gs48,data_clone3 \
#   nohup bash nn/cloud/box_start2.sh runs/r3 28 > runs/r3_start.out 2>&1 &
set -u
DIR=$1; WORKERS=$2; shift 2   # remaining args go to nn/loop.py
INIT=${INIT:-models/v3ch.pt}
BASE=${BASE:-data_clone3}
MASK=${MASK:-1}   # MASK=0 = omniscient net (sees opponent hand/face-downs like the search does)
MASKFLAG=""; [ "$MASK" = "1" ] && MASKFLAG="--mask"
cd /root/yugioh_bot
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$DIR"
rm -f "$DIR/STOP"
exec bash nn/cloud/run_forever.sh "$DIR" --games 1000 --workers "$WORKERS" --sims 48 \
  --init "$INIT" --base-data "$BASE" $MASKFLAG --window 2 --epochs 2 \
  --lr 1e-4 --anchor script --anchor-games 60 --anchor-shards 16 \
  --train-device cuda --eval-server --eval-device cuda "$@"
