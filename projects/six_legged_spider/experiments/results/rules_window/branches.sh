#!/bin/bash
# Scratch branches of a frozen copy of runs/race-ds-legs-forever at 3 strengths, one after the other,
# 4 workers each; every new champion is kept (generation-stamped) for the "how fast do the breaks fall" table.
GENS=${1:-60}
shift
STRENGTHS=${*:-4 2 8}
PHASE=/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase7
OUT=$PHASE/branches
PARENT=$PHASE/parent/race-ds-legs-forever
mkdir -p "$OUT" "$PARENT"
[ -f "$PARENT/best.json" ] || cp "$PHASE/probe/baseline/race-ds-legs-forever.best.json" "$PARENT/best.json"
[ -f "$PARENT/config.json" ] || cp "/Users/user/Desktop/Research Robotics/runs/race-ds-legs-forever/config.json" "$PARENT/config.json"
cd "/Users/user/Desktop/Research Robotics" || exit 1
for S in $STRENGTHS; do
  NAME=rules-x$S
  SNAPS=$OUT/$NAME-snaps
  mkdir -p "$SNAPS"
  .venv/bin/python -m hexapod.evolve --branch-from "$PARENT" --out "$OUT" --name "$NAME" \
      --rules-until 3 --rules-penalty "$S" --validation-samples 12 \
      --generations "$GENS" --stall-generations 0 --workers 4 > "$OUT/$NAME.log" 2>&1 &
  PID=$!
  LAST=""
  while kill -0 $PID 2>/dev/null; do
    if [ -f "$OUT/$NAME/best.json" ]; then
      NOW=$(stat -f %m "$OUT/$NAME/best.json")
      if [ "$NOW" != "$LAST" ]; then
        G=$(.venv/bin/python -c "import json,sys;print(json.load(open(sys.argv[1])).get('source','x').replace(' ','_'))" "$OUT/$NAME/best.json" 2>/dev/null)
        [ -n "$G" ] && cp "$OUT/$NAME/best.json" "$SNAPS/$G.json"
        LAST=$NOW
      fi
    fi
    sleep 20
  done
  wait $PID
  echo "$NAME exit $?"
done
