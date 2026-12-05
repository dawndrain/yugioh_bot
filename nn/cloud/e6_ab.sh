#!/bin/bash
# Eval v6 (card ~1600 LP + v5 tokens/exposure) vs v3, new search, same seeds as
# newsearch_ab. Waits for expo_ab to finish first. Usage: nohup bash nn/cloud/e6_ab.sh > runs/e6_ab.out 2>&1 &
cd /root/yugioh_bot
while pgrep -f "[e]xpo_ab.sh" > /dev/null; do sleep 60; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs results
M=${M:-models/r7_gen25.pt}
echo "model $M"
python -m ygo.evalserver --model $M --sock /tmp/ev_6.sock --device cuda > logs/ev_6.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-100}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
run e6_gy48_vs_script gy48e6:remote:/tmp/ev_6.sock script 7100
run e6_vs_e3_gy48 gy48e6:remote:/tmp/ev_6.sock gy48e3:remote:/tmp/ev_6.sock 7300
run e6_gs48_vs_script gs48e6 script 7100
run e6_vs_e3_gs48 gs48e6 gs48e3 7300
run e6_vs_e5_gy48 gy48e6:remote:/tmp/ev_6.sock gy48e5:remote:/tmp/ev_6.sock 7300
kill $EV; echo "e6 done"
