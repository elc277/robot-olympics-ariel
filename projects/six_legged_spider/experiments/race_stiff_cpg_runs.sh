#!/bin/bash
# Hardening the fastest stiff-servo gaits on the race course: branches of the two
# stored CPGs that cross it in about 4 s untrained, but break the body rule on
# all 12 courses (improvement review of 31 Oct). Each keeps its parent's stiff
# servo model (assumed, NOT measured), steering gain 2, 4 workers.
#   race-cpg-24     24 bricks, geared servo  (speed-geared-knee45-thigh2-spine2)
#   race-cpg-short  short body, datasheet    (speed-datasheet-knee45-spine1)
# 300 generations, then on until stopped (train_forever.py, never from random).
# Stop: pkill -TERM -f "train_forever.py race-cpg"
# Run this script again to continue exactly where it stopped; running it while
# they run starts duplicates.
cd "$(dirname "$0")/.."
RACE=(--terrains race --randomize-course --course-keep-first
      --randomize-samples 4 --validation-samples 12
      --course-friction-of bumpmat 0.45 1.00 --course-friction-of cardboard 0.25 0.50
      --course-friction-of turf 0.25 0.60 --course-torsional 0.005 0.03
      --ramp-probability 1 --ramp-angle 8 12 --ramp-run 0.45 0.55
      --bump-shift --bump-softness 0 1.5 --section-height-of turf 0.006 0.014
      --steering 2 --generations 300)
start() {  # name, parent
    nohup .venv/bin/python experiments/train_forever.py "$1" --workers 4 --new \
        --branch-from "runs/$2" "${RACE[@]}" \
        < /dev/null >> "experiments/results/forever_$1.log" 2>&1 &
    echo "$1 pid $!"
}
start race-cpg-24 speed-geared-knee45-thigh2-spine2
start race-cpg-short speed-datasheet-knee45-spine1
