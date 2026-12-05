#!/bin/bash
# after the leaf-turn A/B: rebuild the engine (zone-agnostic table fixes) and
# run the table-vs-none rows
cd /root/yugioh_bot
while pgrep -f "leaf_turn_ab[.]sh" > /dev/null; do sleep 30; done
cd deps && bash build_duelserver.sh > /dev/null 2>&1; cd ..
bash nn/cloud/zone_tt_ab.sh > runs/zone_tt_ab.out 2>&1
echo "after leaf done"
