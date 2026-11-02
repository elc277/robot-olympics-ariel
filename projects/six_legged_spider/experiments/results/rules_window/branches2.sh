#!/bin/bash
# The re-probe after the failure-score fix: scratch branches of the frozen race-ds-legs-forever champion,
# one after the other, 4 workers each. usage: branches2.sh GENS "SEED:STRENGTH ..."
GENS=$1
PHASE=/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase7
OUT=$PHASE/fix/branches
PARENT=$PHASE/parent/race-ds-legs-forever
mkdir -p "$OUT"
cd "/Users/user/Desktop/Research Robotics" || exit 1
for PAIR in $2; do
  SEED=${PAIR%%:*}; S=${PAIR##*:}
  NAME=rules-x$S-s$SEED
  SNAPS=$OUT/$NAME-snaps
  mkdir -p "$SNAPS"
  .venv/bin/python -m hexapod.evolve --branch-from "$PARENT" --out "$OUT" --name "$NAME" \
      --rules-until 3 --rules-penalty "$S" --validation-samples 12 --seed "$SEED" \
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
