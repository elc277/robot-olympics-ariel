#!/bin/zsh
# Round 2 (13 October): body neighbours of the winner, then steering-aware and
# worst-floor refinements of runs/fast-k45t1s1 on all four floors.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY experiments/spacing_speed.py --seeds 42 1 --servos ariel \
    --bodies knee45-thigh1-spine1 knee45-thigh1-spine2 knee45-thigh2-spine1 knee45-thigh2-spine2
FLOORS=(linoleum carpet rugged_carpet flat)
[[ -f runs/fast-steer/best.json ]] && grep -q '"finished": true' runs/fast-steer/best.json || \
  $PY -m hexapod.evolve --branch-from runs/fast-k45t1s1 --name fast-steer --overwrite \
      --steering --terrains $FLOORS --generations 150
[[ -f runs/fast-steer-min/best.json ]] && grep -q '"finished": true' runs/fast-steer-min/best.json || \
  $PY -m hexapod.evolve --branch-from runs/fast-k45t1s1 --name fast-steer-min --overwrite \
      --steering --aggregate min --terrains $FLOORS --generations 150
echo "round2 done"
