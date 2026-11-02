#!/bin/zsh
cd /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk
export PYTHONPATH="/Users/user/Desktop/Research Robotics" PYTHONDONTWRITEBYTECODE=1
PY="/Users/user/Desktop/Research Robotics/.venv/bin/python"
date
"$PY" -m hexapod.evolve --name sk7-legs-noslew --out /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk/runs --branch-from "/Users/user/Desktop/Research Robotics/runs/race24-legs-forever" --terrains flat --calibration /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/noslew.json --generations 45 --sigma0 0.15 --stall-generations 0 --workers 2 --seed 7 > r7a.log 2>&1
date
"$PY" -m hexapod.evolve --name sk7-legs-noslew-2 --out /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk/runs --branch-from /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk/runs/sk7-legs-noslew --terrains flat --generations 110 --sigma0 0.1 --stall-generations 0 --workers 2 --seed 7 > r7b.log 2>&1
date
