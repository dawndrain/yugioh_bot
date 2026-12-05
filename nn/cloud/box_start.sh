#!/bin/bash
# On the box: anchor matches for the new search, then the loop, forever.
# Usage: nohup bash nn/cloud/box_start.sh > runs/box_start.out 2>&1 &
set -u
cd /root/yugioh_bot
mkdir -p runs results logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# step 2: anchors (the local ones competed with other jobs for cores)
python nn/matches.py --a gs48 --b script --games 60 --shards 16 --seed 3000 \
  --out results/box_gs48_vs_script.json > logs/box_gs48_vs_script.log 2>&1
python nn/matches.py --a gn48:models/v3ch.pt --b script --games 60 --shards 16 --seed 3100 \
  --out results/box_gn48v3ch_vs_script.json > logs/box_gn48v3ch_vs_script.log 2>&1
python nn/matches.py --a gs48 --b exit48 --games 60 --shards 16 --seed 3200 \
  --out results/box_gs48_vs_exit48.json > logs/box_gs48_vs_exit48.log 2>&1
# step 3: the loop, resumable, restarted on any exit
exec bash nn/cloud/run_forever.sh runs/r1 --games 1000 --workers 28 --sims 48 \
  --init models/v3ch.pt --base-data data_clone3 --mask --window 2 --epochs 2 \
  --lr 1e-4 --anchor script --anchor-games 60 --anchor-shards 16 \
  --train-device cuda
