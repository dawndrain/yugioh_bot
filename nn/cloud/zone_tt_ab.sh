#!/bin/bash
# Zone-agnostic transposition table (canonical key + signature replay) vs no
# table: 128 sims, 300 games each vs script, same seeds as nn/cloud/tt_big.sh.
cd /root/yugioh_bot
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YGO_PRIOR_MIX=0.1
mkdir -p logs results
M=${M:-models/r7_gen25.pt}
python -m ygo.evalserver --model $M --sock /tmp/ev_z.sock --device cuda > logs/ev_z.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-300}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=1 YGO_SIMS_PER_CAND=1000 run zone_tt_gy128e6_vs_script gy128e6:remote:/tmp/ev_z.sock script 7200
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=0 YGO_SIMS_PER_CAND=1000 run zone_none_gy128e6_vs_script gy128e6:remote:/tmp/ev_z.sock script 7200
kill $EV; echo "zone tt ab done"
