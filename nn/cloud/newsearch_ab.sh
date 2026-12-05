#!/bin/bash
# Elo estimate of the new search (forced prompts free + interchangeable
# candidates merged + no normal-spell sets) against the old search, both
# with quiescence and eval v3, same seeds. Model: the newest r7 net.
# Usage on the box:  nohup bash nn/cloud/newsearch_ab.sh > runs/newsearch_ab.out 2>&1 &
cd /root/yugioh_bot
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs results
M=${M:-$(ls models/r7_gen*.pt runs/r7/models/gen*.pt 2>/dev/null | sort -V | tail -1)}
echo "model $M"
python -m ygo.evalserver --model $M --sock /tmp/ev_ns.sock --device cuda > logs/ev_ns.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-100}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
OLD="YGO_AUTO_STEP=0 YGO_DEDUP=0 YGO_SET_SPELLS=1"
run new_gy48e3_vs_script gy48e3:remote:/tmp/ev_ns.sock script 7100
env $OLD bash -c "$(declare -f run); G=$G; SH=$SH; run old_gy48e3_vs_script gy48e3:remote:/tmp/ev_ns.sock script 7100"
run new_gs48e3_vs_script gs48e3 script 7100
env $OLD bash -c "$(declare -f run); G=$G; SH=$SH; run old_gs48e3_vs_script gs48e3 script 7100"
run new_gy48e3_vs_gs48e3 gy48e3:remote:/tmp/ev_ns.sock gs48e3 7200
run new_gy24e3_vs_script gy24e3:remote:/tmp/ev_ns.sock script 7100
kill $EV; echo "newsearch done"
