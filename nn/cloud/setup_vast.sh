#!/bin/bash
# Provision a vast.ai box (pytorch image) for self-play + training.
# From the Mac:
#   vastai create instance <OFFER> --image pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime \
#       --disk 40 --label yugioh --ssh --direct --onstart-cmd 'bash -lc "sleep infinity"'
#   rsync -az -e "ssh -p $PORT" --exclude-from=cloud/rsync_exclude.txt ./ root@$HOST:/root/yugioh_bot/
#   ssh -p $PORT root@$HOST 'bash /root/yugioh_bot/cloud/setup_vast.sh'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git build-essential clang sqlite3 rsync > /dev/null
cd /root/yugioh_bot
sed 's/libocgcore.dylib/libocgcore.so/' deps/build_core.sh > deps/build_core_linux.sh
CXX=clang++ bash deps/build_core_linux.sh
clang++ -O2 -std=c++17 -I deps/ygopro-core/lua/src -I deps/ygopro-core/lua \
  -include deps/ygopro-core/lua/luaconf-customize.h deps/luadump.cpp \
  deps/ygopro-core/obj/lua_*.o -o deps/luadump
rm -rf deps/luac_cache
pip install -q numpy scipy
python nn/smoke_test.py 2 | tail -3
echo "ready"
