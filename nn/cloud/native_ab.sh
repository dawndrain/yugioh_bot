#!/bin/bash
# Native tree (+ transposition table) vs the Python tree, same net/seeds, vs
# script. Waits for the sims ladder. Usage: nohup bash nn/cloud/native_ab.sh > runs/native_ab.out 2>&1 &
cd /root/yugioh_bot
while pgrep -f "[s]ims_ladder.sh|[r]aw_r9.sh|[r]erun_e6e5.sh|[m]ix_ab.sh" > /dev/null; do sleep 60; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YGO_PRIOR_MIX=0.1
mkdir -p logs results
M=${M:-models/r7_gen25.pt}
python -m ygo.evalserver --model $M --sock /tmp/ev_n.sock --device cuda > logs/ev_n.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-100}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=1 run native_tt_gy48e6_vs_script gy48e6:remote:/tmp/ev_n.sock script 7100
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=0 run native_gy48e6_vs_script gy48e6:remote:/tmp/ev_n.sock script 7100
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=1 YGO_SIMS_PER_CAND=1000 run native_tt_gy128e6_vs_script gy128e6:remote:/tmp/ev_n.sock script 7100
YGO_NATIVE_SEARCH=1 YGO_EXPAND_ALL=1 run native_xall_gy48e6_vs_script gy48e6:remote:/tmp/ev_n.sock script 7100
YGO_NATIVE_SEARCH=1 YGO_EXPAND_ALL=1 run native_xall_gy24e6_vs_script gy24e6:remote:/tmp/ev_n.sock script 7100
YGO_NATIVE_SEARCH=1 YGO_EXPAND_ALL=1 run native_xall_gs48e6_vs_script gs48e6 script 7100
kill $EV; echo "native ab done"
