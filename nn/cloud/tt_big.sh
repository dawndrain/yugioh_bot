#!/bin/bash
# Decide the transposition table on more games: fixed table vs none, 128 sims,
# 300 games each vs script, fresh seeds. Waits for tt_fix_ab.sh to finish.
cd /root/yugioh_bot
while pgrep -f "[t]t_fix_ab.sh" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YGO_PRIOR_MIX=0.1
mkdir -p logs results
M=${M:-models/r7_gen25.pt}
python -m ygo.evalserver --model $M --sock /tmp/ev_b.sock --device cuda > logs/ev_b.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-300}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=1 YGO_SIMS_PER_CAND=1000 run big_ttfix_gy128e6_vs_script gy128e6:remote:/tmp/ev_b.sock script 7200
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=0 YGO_SIMS_PER_CAND=1000 run big_native_gy128e6_vs_script gy128e6:remote:/tmp/ev_b.sock script 7200
kill $EV; echo "tt big done"
