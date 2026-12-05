#!/bin/bash
# Record three watchable games per generation for the replay theater:
#   self   the generation's net searching both sides
#   script the net's search against the scripted agent
#   gs48   the net's prior against the script's prior in the same search
# Decks and seeds vary by generation (deterministic in G) so the theater is
# not the same three matchups every time; about a third of games are mirrors,
# like self-play. Search settings mirror the run (128 sims, 64/candidate cap,
# native tree). Usage on the box:  nohup bash nn/cloud/record_gens.sh runs/r9 &
cd /root/yugioh_bot
DIR=${1:-runs/r9}; EV=${EV:-9}; SIMS=${SIMS:-128}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YGO_PRIOR_MIX=${YGO_PRIOR_MIX:-0.1}
export YGO_SIMS_PER_CAND=${YGO_SIMS_PER_CAND:-64} YGO_NATIVE_SEARCH=${YGO_NATIVE_SEARCH:-1} YGO_TRANSPOSE=${YGO_TRANSPOSE:-0}
mkdir -p $DIR/replays
pick() {  # pick <gen> <k> -> "deck0 deck1 seed"
  python - "$1" "$2" <<'PY'
import random, sys
g, k = int(sys.argv[1]), int(sys.argv[2])
decks = ["goat_control", "chaos_turbo", "warrior", "panda_burn"]
r = random.Random(g * 7 + k)
if r.random() < 0.34: a = b = r.choice(decks)
else: a, b = r.sample(decks, 2)
print(a, b, 1000 + g * 13 + k * 5)
PY
}
while true; do
  for M in $(ls $DIR/models/gen*.pt 2>/dev/null | sort -V | tail -12); do
    G=$(basename $M .pt | sed 's/gen//')
    if [ ! -f $DIR/replays/gen${G}_self.json ]; then read D0 D1 S < <(pick $G 0)
      python nn/replay_record.py --p0 gy${SIMS}e$EV:$M --p1 gy${SIMS}e$EV:$M --deck0 $D0 --deck1 $D1 --seed $S --out $DIR/replays/gen${G}_self.json > /dev/null 2>&1; fi
    if [ ! -f $DIR/replays/gen${G}_script.json ]; then read D0 D1 S < <(pick $G 1)
      python nn/replay_record.py --p0 gy${SIMS}e$EV:$M --p1 script --deck0 $D0 --deck1 $D1 --seed $S --out $DIR/replays/gen${G}_script.json > /dev/null 2>&1; fi
    if [ ! -f $DIR/replays/gen${G}_gs48.json ]; then read D0 D1 S < <(pick $G 2)
      python nn/replay_record.py --p0 gy${SIMS}e$EV:$M --p1 gs48e$EV --deck0 $D0 --deck1 $D1 --seed $S --out $DIR/replays/gen${G}_gs48.json > /dev/null 2>&1; fi
  done
  sleep 120
done
