#!/bin/bash
# A fresh network search for the real motor on the real course model: the race
# preset (mat first, whole robot on it, the other two sections shuffled, turf
# firm top 6-14 mm) under experiments/datasheet_servo.json (the SER0019's 6 V
# datasheet torque and speed; kp and kv are assumptions; NOT a measurement).
# Fresh because gaits do not transfer between servo models. Randomisation
# varies gains and torque +-15 % per rollout; the no-load speed stays fixed.
# 300 generations, then on until stopped (train_forever.py, never from random).
# Stop only this run: pkill -TERM -f "train_forever.py race-ds-legs"
# Run this script again to continue exactly where it stopped; running it while
# it runs starts a duplicate.
cd "$(dirname "$0")/.."
nohup .venv/bin/python experiments/train_forever.py race-ds-legs --workers 6 --new \
    --controller neural-legs --cma-diagonal --start tripod --seed 42 \
    --knee-rotation 45 --upper-leg-bricks 2 --spine-spacer-bricks 2 \
    --min-leg-gap 0.01 --legs-from-start \
    --calibration experiments/datasheet_servo.json \
    --terrains race --randomize-course --course-keep-first \
    --randomize-samples 4 --validation-samples 12 \
    --course-friction-of bumpmat 0.45 1.00 --course-friction-of cardboard 0.25 0.50 \
    --course-friction-of turf 0.25 0.60 --course-torsional 0.005 0.03 \
    --ramp-probability 1 --ramp-angle 8 12 --ramp-run 0.45 0.55 \
    --bump-shift --bump-softness 0 1.5 --section-height-of turf 0.006 0.014 \
    --generations 300 \
    < /dev/null >> experiments/results/forever_race-ds-legs.log 2>&1 &
echo "race-ds-legs pid $!"
