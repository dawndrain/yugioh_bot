#!/bin/bash
# Eval v5 (v4 tokens-at-a-quarter + exposure floor: the opponent is assumed
# to summon an 1800 beater next turn) vs eval v3, new search engine, same
# seeds as nn/cloud/newsearch_ab.sh. Usage: nohup bash nn/cloud/expo_ab.sh > runs/expo_ab.out 2>&1 &
cd /root/yugioh_bot
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs results
M=${M:-models/r7_gen25.pt}
echo "model $M"
python -m ygo.evalserver --model $M --sock /tmp/ev_x.sock --device cuda > logs/ev_x.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-100}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
run e5_gy48_vs_script gy48e5:remote:/tmp/ev_x.sock script 7100
run e5_vs_e3_gy48 gy48e5:remote:/tmp/ev_x.sock gy48e3:remote:/tmp/ev_x.sock 7300
run e5_gs48_vs_script gs48e5 script 7100
run e5_vs_e3_gs48 gs48e5 gs48e3 7300
kill $EV; echo "expo done"
