#!/bin/bash
# Build the native engine child (deps/duelserver) against libocgcore.
set -euo pipefail
cd "$(dirname "$0")"
if [ "$(uname)" = "Darwin" ]; then
  clang++ -O2 -std=c++17 -I . duelserver.cpp -L . -locgcore -Wl,-rpath,@loader_path -o duelserver
  # the dylib was linked with a relative install name; point at our copy
  install_name_tool -change ../libocgcore.dylib @loader_path/libocgcore.dylib duelserver
else
  ${CXX:-clang++} -O2 -std=c++17 -I . duelserver.cpp -L . -locgcore -Wl,-rpath,'$ORIGIN' -o duelserver
fi
echo "built $(pwd)/duelserver"
