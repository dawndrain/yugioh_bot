#!/bin/bash
# YGO_PRIOR_MIX (uniform blend into the non-root selection policy) A/B, eval v6,
# same seeds as the other A/Bs. Waits for e6_ab to finish first.
# Usage: nohup bash nn/cloud/mix_ab.sh > runs/mix_ab.out 2>&1 &
cd /root/yugioh_bot
while pgrep -f "[e]6_ab.sh" > /dev/null; do sleep 60; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs results
M=${M:-models/r7_gen25.pt}
echo "model $M"
python -m ygo.evalserver --model $M --sock /tmp/ev_m.sock --device cuda > logs/ev_m.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-100}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
YGO_PRIOR_MIX=0.1 run mix10_gy48e6_vs_script gy48e6:remote:/tmp/ev_m.sock script 7100
YGO_PRIOR_MIX=0.25 run mix25_gy48e6_vs_script gy48e6:remote:/tmp/ev_m.sock script 7100
YGO_PRIOR_MIX=0.1 run mix10_gs48e6_vs_script gs48e6 script 7100
kill $EV; echo "mix done"
