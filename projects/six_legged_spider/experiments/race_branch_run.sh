#!/bin/bash
# The best soft-servo network on the race course: race-legs, a branch of
# runs/lab-legs-forever onto TERRAINS["race"] (mat first, whole robot on it, the
# other two sections in both orders, turf firm top 6-14 mm). CMA-ES starts at the
# champion, step size 0.1; bands follow their surfaces by name. 4 workers.
# 300 generations, then on until stopped (train_forever.py, never from random).
# Stop only this run: pkill -TERM -f "train_forever.py race-legs"
# Run this script again to continue exactly where it stopped; running it while
# it runs starts a duplicate.
cd "$(dirname "$0")/.."
nohup .venv/bin/python experiments/train_forever.py race-legs --workers 4 --new \
    --branch-from runs/lab-legs-forever --terrains race --course-keep-first \
    --section-height-of turf 0.006 0.014 --generations 300 \
    < /dev/null >> experiments/results/forever_race-legs.log 2>&1 &
echo "race-legs pid $!"
