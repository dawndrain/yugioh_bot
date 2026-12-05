#!/bin/bash
# Eval versions head to head (the e-suffix is per entrant, so both sides can
# differ): does v9 (lethal) / v8 (set traps, flip bonus) beat v6 with the same
# net and budget? 300 games each, 128 sims, native tree, table off, cap lifted.
# Waits for after_leaf.sh (zone-table A/B).
cd /root/yugioh_bot
while pgrep -f "after_leaf[.]sh" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YGO_PRIOR_MIX=0.1 YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=0 YGO_SIMS_PER_CAND=1000
mkdir -p logs results
M=${M:-models/r7_gen25.pt}
python -m ygo.evalserver --model $M --sock /tmp/ev_h.sock --device cuda > logs/ev_h.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-300}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
run h2h_e9_vs_e6 gy128e9:remote:/tmp/ev_h.sock gy128e6:remote:/tmp/ev_h.sock 7500
run h2h_e8_vs_e6 gy128e8:remote:/tmp/ev_h.sock gy128e6:remote:/tmp/ev_h.sock 7500
run h2h_e9_vs_e8 gy128e9:remote:/tmp/ev_h.sock gy128e8:remote:/tmp/ev_h.sock 7500
kill $EV; echo "eval h2h done"
