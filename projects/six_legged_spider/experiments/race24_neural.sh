#!/bin/bash
# Networks against the CPG on the 24-brick race body (fast-l: 45 deg knee,
# 2 thigh bricks, 2 spine spacers), all four floors, legs checked from t = 0.
# Networks: 300 generations, then on until stopped (train_forever.py);
# the CPG: 800 generations with gyro steering, then it stops.
# Stop everything: pkill -TERM -f experiments/train_forever.py
# Run this script again to continue exactly where it stopped.
cd "$(dirname "$0")/.."
COMMON=(--terrains flat linoleum carpet rugged_carpet --knee-rotation 45 --upper-leg-bricks 2
        --spine-spacer-bricks 2 --min-leg-gap 0.01 --legs-from-start --seed 42)
PY=.venv/bin/python
nohup $PY experiments/train_forever.py race24-legs --workers 4 --new --controller neural-legs \
    --cma-diagonal --generations 300 "${COMMON[@]}" < /dev/null >> experiments/results/forever_race24-legs.log 2>&1 &
nohup $PY experiments/train_forever.py race24-contact --workers 4 --new --controller neural-legs-contact \
    --cma-diagonal --generations 300 "${COMMON[@]}" < /dev/null >> experiments/results/forever_race24-contact.log 2>&1 &
nohup $PY experiments/train_forever.py race24-cpg --workers 2 --no-forever --new --controller oscillator \
    --steering --generations 800 "${COMMON[@]}" < /dev/null >> experiments/results/forever_race24-cpg.log 2>&1 &
# The foot-switch network seeded with the 16-brick champion (cvn-contact-diag-
# seed1-forever, which walks on this body unchanged: 4.42), a branch: CMA-ES
# starts at its weights with step size 0.1 (started 15 Oct).
nohup $PY experiments/train_forever.py race24-contact-seeded --workers 4 --new \
    --branch-from runs/cvn-contact-diag-seed1-forever --generations 300 "${COMMON[@]}" \
    < /dev/null >> experiments/results/forever_race24-contact-seeded.log 2>&1 &
