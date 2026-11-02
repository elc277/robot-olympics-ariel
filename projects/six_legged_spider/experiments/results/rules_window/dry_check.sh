#!/bin/bash
# The evolve arguments of experiments/race_clean_runs.sh (read from the script itself, by
# sourcing it), one generation each, one after the other, 4 workers, under --out in scratch.
FIN=/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase7/finish
OUT=$FIN/dry
rm -rf "$OUT"; mkdir -p "$OUT"
cd "/Users/user/Desktop/Research Robotics" || exit 1
source experiments/race_clean_runs.sh
for PAIR in race-clean-legs:race-ds-legs-forever race-clean-cpg-24:race-cpg-24-forever race-clean-cpg-short:race-cpg-short-forever; do
  NAME=${PAIR%%:*}; PARENT=${PAIR##*:}
  .venv/bin/python -m hexapod.evolve --name "$NAME" --out "$OUT" --branch-from "runs/$PARENT" \
      "${CLEAN[@]}" --generations 1 --workers 4 > "$OUT/$NAME.log" 2>&1
  echo "$NAME exit $?"
done
echo finished
