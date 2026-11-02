#!/bin/zsh
cd /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/rs
export PYTHONPATH="/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/rs" PYTHONDONTWRITEBYTECODE=1
PY="/Users/user/Desktop/Research Robotics/.venv/bin/python"
date
"$PY" drive.py noslew -- --name sk-L-ns --out /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk/runs --branch-from "/Users/user/Desktop/Research Robotics/runs/race24-legs-forever" --terrains flat --workers 1 --sigma0 0.03 --generations 60 > /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk/r3a.log 2>&1
date
"$PY" drive.py noslew -- --name sk-L-ns2 --out /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk/runs --branch-from /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk/runs/sk-L-ns --terrains flat --workers 1 --sigma0 0.03 --generations 45 > /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk/r3b.log 2>&1
date
