#!/bin/bash
# Strength vs simulation budget on the current engine (eval v6, forced prompts
# free, merged candidates), same seeds; the per-candidate cap is lifted so the
# nominal budget applies. Also the raw policy. Waits for the earlier queue.
# Usage: nohup bash nn/cloud/sims_ladder.sh > runs/sims_ladder.out 2>&1 &
cd /root/yugioh_bot
while pgrep -f "[r]aw_r9.sh|[r]erun_e6e5.sh|[m]ix_ab.sh" > /dev/null; do sleep 60; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YGO_SIMS_PER_CAND=1000 YGO_PRIOR_MIX=0.1
mkdir -p logs results
M=${M:-models/r7_gen25.pt}
echo "model $M"
python -m ygo.evalserver --model $M --sock /tmp/ev_l.sock --device cuda > logs/ev_l.log 2>&1 &
EV=$!; sleep 20
G=${GAMES:-100}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
for S in 16 32 64 128 256; do run ladder_gy${S}e6_vs_script gy${S}e6:remote:/tmp/ev_l.sock script 7100; done
run ladder_raw_vs_script nn:$M script 7100
for S in 16 64 256; do run ladder_gs${S}e6_vs_script gs${S}e6 script 7100; done
kill $EV; echo "ladder done"
