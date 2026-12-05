#!/bin/bash
# Build libocgcore.dylib from edo9300/ygopro-core on macOS arm64.
# Lua is compiled as C++ (the core includes lua.h without extern "C",
# matching the upstream premake setup).
set -euo pipefail
cd "$(dirname "$0")/ygopro-core"

# local core patch: under DUEL_PSEUDO_SHUFFLE a card "shuffled into" the
# deck goes to the bottom instead of staying on top (dbook/reconstruct.py
# relies on it; see README "DuelingBook replays"). Applied once.
if git apply --check ../ygopro-core-pseudo-shuffle.patch 2>/dev/null; then
  git apply ../ygopro-core-pseudo-shuffle.patch
fi

OUT=../libocgcore.dylib
BUILD=obj
mkdir -p "$BUILD"

CXX=clang++
COMMON="-O2 -fPIC -std=c++17 -DOCGCORE_EXPORT_FUNCTIONS -fvisibility=hidden"

LUA_EXCLUDE="lbitlib lcorolib ldblib linit loadlib loslib ltests lua luac lutf8lib onelua"
objs=()

for f in lua/src/*.c; do
  base=$(basename "$f" .c)
  skip=0
  for ex in $LUA_EXCLUDE; do [ "$base" = "$ex" ] && skip=1; done
  [ $skip = 1 ] && continue
  o="$BUILD/lua_$base.o"
  [ "$o" -nt "$f" ] || $CXX -x c++ $COMMON -I lua -include lua/luaconf-customize.h -c "$f" -o "$o" &
  objs+=("$o")
done
wait

for f in *.cpp; do
  base=$(basename "$f" .cpp)
  o="$BUILD/$base.o"
  extra=""
  [ "$base" = "processor_visit" ] && extra="-fno-exceptions"
  [ "$o" -nt "$f" ] || $CXX $COMMON $extra -fno-rtti -I lua/src -c "$f" -o "$o" &
  objs+=("$o")
done
wait

$CXX -shared -o "$OUT" "${objs[@]}"
echo "built $OUT"
