#!/bin/bash
# Continue every training that was paused on 14 Oct (night), exactly where it
# stopped. Each one runs until stopped:
#   pkill -TERM -f experiments/train_forever.py        (CMA-ES networks, 24-brick CPG)
#   pkill -TERM -f "hexapod.neat|hexapod.ppo"          (NEAT, PPO)
cd "$(dirname "$0")/.."
PY=.venv/bin/python
# The 16-brick CMA-ES networks (cvn-*-forever) were stopped on 15 Oct at the
# user's request (settled at 4.11 / 4.10). To continue one anyway:
#   nohup $PY experiments/train_forever.py cvn-contact-diag-seed1-800 --workers 5 &
bash experiments/race24_neural.sh   # 24-brick networks and CPG
bash experiments/neat_ppo_runs.sh   # NEAT and PPO
