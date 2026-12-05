#!/bin/bash
# Keep the generation loop running indefinitely: nn/loop.py is resumable
# (restarts after the newest finished generation), so a crash or a box
# restart just costs the partial generation. Usage on the box:
#   nohup bash nn/cloud/run_forever.sh runs/r1 [extra nn/loop.py args...] > runs/r1.out 2>&1 &
# Stop it with: touch runs/r1/STOP
set -u
DIR=$1; shift
mkdir -p "$DIR"
while true; do
  if [ -f "$DIR/STOP" ]; then echo "STOP file present, exiting"; exit 0; fi
  python nn/loop.py --dir "$DIR" --gens 1000 "$@"
  echo "nn/loop.py exited rc=$? at $(date); restarting in 60s"
  sleep 60
done
