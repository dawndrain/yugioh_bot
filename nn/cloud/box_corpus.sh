#!/bin/bash
# Build a SEARCH-generated base corpus (script-prior Gumbel self-play with
# improved-policy + root_q targets), train a net on it from the honest
# clone, and measure it as a search guide. Waits for the loop to exit
# (touch <run>/STOP first). Usage: nohup bash nn/cloud/box_corpus.sh > runs/corpus.out 2>&1 &
set -u
cd /root/yugioh_bot
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while pgrep -f "nn/loop.py --di[r]" > /dev/null; do sleep 30; done
echo "loop stopped at $(date); generating corpus"
python nn/selfplay.py --games 108 --workers 28 --sims 48 --teacher script --pcap 0.25,4 \
  --seed 77000 --out data_search_gs48 > logs/corpus_gs48.log 2>&1
echo "corpus done at $(date): $(grep -c '' data_search_gs48/games.jsonl) games"
python nn/train.py --data data_search_gs48 --epochs 4 --lr 1e-4 --mask --init models/v3ch.pt \
  --device cuda --out models/sl_gs48_from_v3ch.pt > logs/train_sl_gs48.log 2>&1
python nn/train.py --data data_search_gs48,data_clone3 --epochs 4 --lr 1e-4 --mask --init models/v3ch.pt \
  --device cuda --out models/sl_gs48_mix.pt > logs/train_sl_gs48_mix.log 2>&1
for m in sl_gs48_from_v3ch sl_gs48_mix; do
  python -m ygo.evalserver --model models/$m.pt --sock /tmp/ev_$m.sock --device cuda > logs/ev_$m.log 2>&1 &
  EV=$!; sleep 15
  python nn/matches.py --a gn48:remote:/tmp/ev_$m.sock --b script --games 60 --shards 16 --seed 3300 \
    --out results/box_gn48_${m}_vs_script.json > logs/box_gn48_${m}_vs_script.log 2>&1
  kill $EV
  echo "$m: $(grep '^goat' logs/box_gn48_${m}_vs_script.log)"
done
echo "corpus pipeline done at $(date)"
