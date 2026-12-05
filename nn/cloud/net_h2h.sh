#!/bin/bash
# Did the net learn? r10 nets head to head (Dawn's rule: no weak opponents).
# raw = the net alone (no search); gyN = same search budget, different priors.
# Two eval servers so both sides can be different nets. 300 games per row.
cd /root/yugioh_bot
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YGO_PRIOR_MIX=0.1 YGO_NATIVE_SEARCH=1 YGO_TRANSPOSE=1 YGO_SIMS_PER_CAND=64
mkdir -p logs results
python -m ygo.evalserver --model models/r10_gen235.pt --sock /tmp/ev_new.sock --device cuda > logs/ev_new.log 2>&1 &
EV1=$!
python -m ygo.evalserver --model models/r10_gen88.pt --sock /tmp/ev_old.sock --device cuda > logs/ev_old.log 2>&1 &
EV2=$!; sleep 25
G=${GAMES:-300}; SH=${SHARDS:-25}
run() { python nn/matches.py --a "$2" --b "$3" --games $G --shards $SH --seed $4 --out results/$1.json > logs/$1.log 2>&1; echo "$1: $(grep '^goat' logs/$1.log | sed 's/goat_control+//g; s/:remote:[^ ]*//g')"; }
run neth2h_raw_235_vs_88   nn:models/r10_gen235.pt nn:models/r10_gen88.pt 7600
run neth2h_raw_235_vs_59   nn:models/r10_gen235.pt nn:models/r10_gen59.pt 7600
run neth2h_gy48_235_vs_88  gy48e9:remote:/tmp/ev_new.sock  gy48e9:remote:/tmp/ev_old.sock  7600
run neth2h_gy128_235_vs_88 gy128e9:remote:/tmp/ev_new.sock gy128e9:remote:/tmp/ev_old.sock 7600
kill $EV1 $EV2; echo "net h2h done"
