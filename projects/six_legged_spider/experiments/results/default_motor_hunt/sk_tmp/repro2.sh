#!/bin/zsh
cd /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk
export PYTHONPATH="/Users/user/Desktop/Research Robotics" PYTHONDONTWRITEBYTECODE=1
PY="/Users/user/Desktop/Research Robotics/.venv/bin/python"
date
"$PY" -m hexapod.evolve --name sk-bl-t3s3-legs --branch-from "/Users/user/Desktop/Research Robotics/runs/race24-legs-forever" --out /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk/runs --upper-leg-bricks 3 --spine-spacer-bricks 3 --terrains flat --generations 100 --workers 1 --stall-generations 0 > r2.log 2>&1
date
