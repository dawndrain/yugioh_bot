#!/bin/bash
# Transposition table after the edge-autos fix (attach() recorded the
# transposition target's forced prompts on the new edge, so replays
# through it diverged and were scored as losses: gy48e6 +156 vs +449
# without the table). Same seeds/model as nn/cloud/native_ab.sh.
cd /root/yugioh_bot
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YGO_PRIOR_MIX=0.1
mkdir -p logs results
M=${M:-models/r7_gen25.pt}
python -m ygo.evalserver --model $M --sock /tmp/ev_t.sock --device cuda > logs/ev_t.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-100}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=1 run ttfix_gy48e6_vs_script gy48e6:remote:/tmp/ev_t.sock script 7100
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=1 YGO_SIMS_PER_CAND=1000 run ttfix_gy128e6_vs_script gy128e6:remote:/tmp/ev_t.sock script 7100
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=0 YGO_SIMS_PER_CAND=1000 run native_gy128e6_vs_script gy128e6:remote:/tmp/ev_t.sock script 7100
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=1 YGO_EXPAND_ALL=1 run xall_tt_gy48e6_vs_script gy48e6:remote:/tmp/ev_t.sock script 7100
YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=1 YGO_EXPAND_ALL=1 run xall_tt_gy24e6_vs_script gy24e6:remote:/tmp/ev_t.sock script 7100
kill $EV; echo "tt fix ab done"
