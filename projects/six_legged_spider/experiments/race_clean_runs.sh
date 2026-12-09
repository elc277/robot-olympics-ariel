#!/bin/bash
# The rules judged on the race, not on the whole rollout (METHODOLOGY 9.18): three
# branches on TERRAINS["race"] of the fastest stiff-servo runs, with the rules
# window up to 3 m at strength x4 (the recommended default, a judgement call: two
# probe seeds do not separate x4 from x8; no strength cleared the rules in 80
# generations). --legs-from-start matters for the two CPGs: their parents leave the
# legs unjudged for the first second, about a quarter of a fast race.
#   race-clean-legs       8 workers  branch of runs/race-ds-legs-forever
#   race-clean-cpg-24     5 workers  branch of runs/race-cpg-24-forever
#   race-clean-cpg-short  5 workers  branch of runs/race-cpg-short-forever
# Each keeps its parent's assumed stiff servo and every other setting; it starts at
# the champion the parent holds on the first start (step size 0.1), so a parent that
# is still training moves that start. 300 generations, then on until stopped
# (train_forever.py, never from random).
# 18 workers on 18 cores: anything else running shares them (the parents' own
# supervisors use 14; stopping them is a separate decision).
# Stop only these: pkill -TERM -f "train_forever.py race-clean"
# Run this script again to continue exactly where it stopped; running it while
# they run starts duplicates. Sourcing it (a test, a dry check) starts nothing: it
# only defines CLEAN and start.
CLEAN=(--terrains race --rules-until 3 --rules-penalty 4 --legs-from-start
       --generations 300)
start() {  # name, workers, parent
    nohup .venv/bin/python experiments/train_forever.py "$1" --workers "$2" --new \
        --branch-from "runs/$3" "${CLEAN[@]}" \
        < /dev/null >> "experiments/results/forever_$1.log" 2>&1 &
    echo "$1 pid $!"
}
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    cd "$(dirname "$0")/.." || exit 1
    start race-clean-legs 8 race-ds-legs-forever
    start race-clean-cpg-24 5 race-cpg-24-forever
    start race-clean-cpg-short 5 race-cpg-short-forever
fi
