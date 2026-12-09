#!/bin/bash
# Default ARIEL motor (kp = kv = 1) WITHOUT the project's command speed limit
# (`max_joint_speed` null): what plain ARIEL does, to compare with another team's
# 5.8 s on linoleum (user, 31 Oct). NOT race or robot candidates: these gaits do
# not transfer to the real servo. They live in runs/noslew/ so they stay out of the
# default report tables (PLAN.md stop-doing list: never keep one unlabelled).
#   sprint-noslew  faster, flat only, branch of legs-noslew-2 (the 5.72 s gait)
#   hard-noslew    robust to start phase and floors, branch of the same
#   fresh-noslew   from scratch, because every lineage so far shares one ancestor
# Each ends by itself. Stop only these: pkill -TERM -f "name [a-z]*-noslew"
cd "$(dirname "$0")/.."
PY=.venv/bin/python
nohup $PY -m hexapod.evolve --name sprint-noslew --out runs/noslew --branch-from runs/noslew/legs-noslew-2 \
    --terrains flat --generations 1500 --seed 1 --workers 4 \
    < /dev/null >> experiments/results/sprint-noslew.log 2>&1 &
nohup $PY -m hexapod.evolve --name hard-noslew --out runs/noslew --branch-from runs/noslew/legs-noslew-2 \
    --terrains flat linoleum carpet --randomize --randomize-samples 4 --validation-samples 12 \
    --generations 200 --seed 2 --workers 6 \
    < /dev/null >> experiments/results/hard-noslew.log 2>&1 &
nohup $PY -m hexapod.evolve --name fresh-noslew --out runs/noslew --controller neural-legs --cma-diagonal \
    --terrains flat --knee-rotation 45 --upper-leg-bricks 2 --spine-spacer-bricks 2 --min-leg-gap 0.01 \
    --legs-from-start --calibration runs/noslew/noslew.json --generations 1500 --stall-generations 0 --workers 4 \
    < /dev/null >> experiments/results/fresh-noslew.log 2>&1 &
