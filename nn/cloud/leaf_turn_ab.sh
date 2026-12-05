#!/bin/bash
# Opponent-turn leaf rollout (YGO_LEAF_TURN=1) vs plain quiescence: gen25 net at
# 128 sims vs script, 300 games, same seeds as nn/cloud/tt_big.sh (+449 / +441 base).
# Waits for the sims chain. Native tree, no transposition table, cap lifted.
cd /root/yugioh_bot
while pgrep -f "sims_chain[.]sh" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YGO_PRIOR_MIX=0.1 YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=0 YGO_SIMS_PER_CAND=1000
mkdir -p logs results
M=${M:-models/r7_gen25.pt}
python -m ygo.evalserver --model $M --sock /tmp/ev_l.sock --device cuda > logs/ev_l.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-300}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
YGO_LEAF_TURN=1 run leafturn_gy128e6_vs_script gy128e6:remote:/tmp/ev_l.sock script 7200
YGO_LEAF_TURN=1 run leafturn_gy128e8_vs_script gy128e8:remote:/tmp/ev_l.sock script 7200
YGO_LEAF_TURN=0 run base_gy128e8_vs_script     gy128e8:remote:/tmp/ev_l.sock script 7200
kill $EV; echo "leaf turn ab done"
