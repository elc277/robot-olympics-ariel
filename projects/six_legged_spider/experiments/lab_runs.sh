#!/bin/bash
# Training on the real course model, TERRAINS["lab"] (surface_design.md 5.4, S7):
# cardboard, turf with the 10 deg ramp, bumpy mat; literature friction bands
# until the tilt tests. Four runs, 4 workers each (16 of the 18 cores):
#   lab-fl       CPG, branch of runs/course-fl
#   lab-legs     network with tripod clocks, branch of runs/course-legs
#   lab-cpg      CPG, a fresh search on the race body (course-fl converged early)
#   lab-contact  foot-switch network, branch of runs/race24-contact-seeded-forever
# Each runs 300 generations, then on until stopped (train_forever.py: a copy
# <name>-forever, then branches -b1, -b2, ... from the lineage's best; it never
# restarts from random, which plain `hexapod.evolve --forever` would do).
# Stop everything (each saves first): pkill -TERM -f experiments/train_forever.py
# Run this script again to continue exactly where it stopped; running it while
# they run starts duplicates.
cd "$(dirname "$0")/.."
LAB=(--terrains lab --randomize-course --randomize-samples 4 --validation-samples 12
     --course-friction-of cardboard 0.25 0.50 --course-friction-of turf 0.25 0.60
     --course-friction-of bumpmat 0.45 1.00 --course-torsional 0.005 0.03
     --ramp-probability 1 --ramp-angle 8 12 --ramp-run 0.45 0.55
     --bump-shift --bump-softness 0 1.5 --generations 300)
PY=.venv/bin/python
start() {  # name, then the options of the run
    local name=$1; shift
    nohup $PY experiments/train_forever.py "$name" --workers 4 --new "$@" "${LAB[@]}" \
        < /dev/null >> "experiments/results/forever_$name.log" 2>&1 &
    echo "$name pid $!"
}
start lab-fl --branch-from runs/course-fl
start lab-legs --branch-from runs/course-legs
start lab-contact --branch-from runs/race24-contact-seeded-forever
start lab-cpg --controller oscillator --steering --knee-rotation 45 --upper-leg-bricks 2 \
    --spine-spacer-bricks 2 --min-leg-gap 0.01 --legs-from-start --sigma0 0.3 --seed 7
