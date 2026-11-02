#!/bin/bash
# Hedge for a weak real servo, unattended (user, 1 Nov): the short CPG, then the network, each branched
# onto experiments/weak_geared_servo.json (1.0 N m plus gearbox, a guess, not a measurement) with the whole
# machine. It stops by itself after 12 h, and earlier if macOS records a thermal or performance warning
# or the charger is unplugged. Each run saves first and can be continued with train_forever.py.
# Stop it all: pkill -TERM -f weak_servo_overnight.sh; pkill -TERM -f "train_forever.py weak-"
cd "$(dirname "$0")/.." || exit 1
LOG=experiments/results/weak_servo_overnight.log
SERVO=experiments/weak_geared_servo.json
FIRST_S=${FIRST_S:-7200}; TOTAL_S=${TOTAL_S:-43200}; CHECK_S=${CHECK_S:-60}
say() { echo "$(date '+%d %b %H:%M:%S') $*" >> "$LOG"; }
start() {  # name, parent
    nohup .venv/bin/python experiments/train_forever.py "$1" --workers 16 --new --branch-from "runs/$2" \
        --calibration "$SERVO" --generations 300 < /dev/null >> "experiments/results/forever_$1.log" 2>&1 &
    say "started $1 from $2, pid $!"
}
stop_runs() {
    pkill -TERM -f "experiments/train_forever.py weak-"
    for _ in $(seq 1 60); do pgrep -f "experiments/train_forever.py weak-" > /dev/null || { say "runs stopped and saved: $1"; return; }; sleep 5; done
    say "WARNING: a run did not stop within 5 minutes: $1"
}
unsafe() {  # prints a reason when the machine reports a problem
    local t; t=$(pmset -g therm 2>&1)
    echo "$t" | grep -q "No thermal warning level has been recorded" || { echo "thermal warning: $t"; return; }
    echo "$t" | grep -q "No performance warning level has been recorded" || { echo "performance warning: $t"; return; }
    pmset -g batt 2>&1 | grep -q "AC Power" || echo "not on AC power"
}
watch_until() {  # seconds from the start; returns 1 if it stopped for safety
    while [ "$SECONDS" -lt "$1" ]; do
        why=$(unsafe); if [ -n "$why" ]; then stop_runs "$why"; say "STOPPED FOR SAFETY, nothing restarted: $why"; return 1; fi
        pgrep -f "experiments/train_forever.py weak-" > /dev/null || say "note: no run is alive"
        sleep "$CHECK_S"
    done
}
trap 'stop_runs "stop signal"; exit 0' TERM INT
say "overnight start: first $FIRST_S s, total $TOTAL_S s"
start weak-cpg-short race-clean-cpg-short-forever
watch_until "$FIRST_S" || exit 0
stop_runs "CPG's share is over"
start weak-legs race-clean-legs-forever
watch_until "$TOTAL_S" || exit 0
stop_runs "12 hours are over"
say "finished"
