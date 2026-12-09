#!/bin/bash
# NEAT (evolutionary) and PPO (reinforcement learning, a comparison only)
# against the CMA-ES networks, on the same body, sensors, floors and fitness
# as runs/cvn-* (16-brick fast-steer body, linoleum / carpet / rugged carpet,
# 15 s walks, legs >= 1 cm apart, body >= 2 cm up). Each variant is its own
# run and goes on until stopped:
#   runs/neat-tripod, runs/neat-contact, runs/ppo/ppo-tripod, runs/ppo/ppo-contact
# plus PPO with the tuned settings (hexapod/ppo.py --tuned: decisions at 10 Hz,
# privileged critic, ...), two seeds of tripod and one of contact (started
# 15 Oct; ppo-tuned-tripod continues the seed-42 pilot from iteration 146):
#   runs/ppo/ppo-tuned-tripod, runs/ppo/ppo-tuned-tripod-s1, runs/ppo/ppo-tuned-contact
# Run this script again to continue them exactly where they stopped.
# Stop them (each saves first):
#   pkill -TERM -f "hexapod.neat|hexapod.ppo"
cd "$(dirname "$0")/.."
PY=.venv/bin/python
WORKERS=2
LOGS=experiments/results
start() {  # name, run dir, module, variant, options for a new run...
  local name=$1 dir=$2 module=$3 variant=$4
  shift 4
  if [ -f "$dir/checkpoint.pkl" ] || [ -f "$dir/checkpoint.pt" ]; then
    nohup $PY -m "$module" --resume "$dir" --forever --workers $WORKERS < /dev/null >> "$LOGS/$name.log" 2>&1 &
  else
    nohup $PY -m "$module" --name "$name" --variant "$variant" --forever --workers $WORKERS "$@" \
      < /dev/null >> "$LOGS/$name.log" 2>&1 &
  fi
}
start neat-tripod runs/neat-tripod hexapod.neat tripod
start neat-contact runs/neat-contact hexapod.neat contact
start ppo-tuned-tripod runs/ppo/ppo-tuned-tripod hexapod.ppo tripod --tuned --seed 42
# Stopped 15 Oct at the user's request, stuck at about 0.4 for good: the
# original settings (ppo-tripod 0.41 after 2,700 iterations, ppo-contact 0.42
# after 2,400) and the tuned seeds that never took off (ppo-tuned-tripod-s1
# 0.42 after 1,390, ppo-tuned-contact 0.40 after 1,290). To continue one:
#   start ppo-tripod runs/ppo/ppo-tripod hexapod.ppo tripod
#   start ppo-contact runs/ppo/ppo-contact hexapod.ppo contact
#   start ppo-tuned-tripod-s1 runs/ppo/ppo-tuned-tripod-s1 hexapod.ppo tripod --tuned --seed 1
#   start ppo-tuned-contact runs/ppo/ppo-tuned-contact hexapod.ppo contact --tuned --seed 42
