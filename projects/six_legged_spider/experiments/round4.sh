#!/bin/zsh
# Round 4: refine the two bigger bodies like fast-steer (steering on, four
# floors, leg rule from t = 0), then check the big bodies under the geared servo.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
FLOORS=(linoleum carpet rugged_carpet flat)
refine() {  # parent name
  if [[ -f runs/$2/best.json ]] && grep -q '"finished": true' runs/$2/best.json; then return; fi
  $PY -m hexapod.evolve --branch-from runs/$1 --name $2 --overwrite --steering \
      --legs-from-start --terrains $FLOORS --generations 150
}
refine speed-ariel-knee45-thigh2-spine2-seed1 fast-l
refine speed-ariel-knee45-thigh3-spine3 fast-xl
$PY experiments/spacing_speed.py --seeds 42 --servos geared \
    --bodies knee45-thigh1-spine1 knee45-thigh2-spine2 knee45-thigh3-spine3
echo "round4 done"
