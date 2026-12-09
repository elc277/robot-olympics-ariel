#!/bin/bash
# Exercises experiments/race_clean_runs.sh in a throw-away tree whose .venv/bin/python
# is a stub that records its arguments, so the real training cannot start.
FIN=/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase7/finish
TREE=$FIN/fake_tree
rm -rf "$TREE"; mkdir -p "$TREE/experiments/results" "$TREE/.venv/bin"
cp "/Users/user/Desktop/Research Robotics/experiments/race_clean_runs.sh" "$TREE/experiments/"
cat > "$TREE/.venv/bin/python" <<'STUB'
#!/bin/bash
printf '%s\n' "$*" >> "$(dirname "$0")/../../calls.txt"
STUB
chmod +x "$TREE/.venv/bin/python"

bash -n "$TREE/experiments/race_clean_runs.sh" && echo "syntax ok"

echo "--- sourced (from another directory):"
( cd "$FIN" && source "$TREE/experiments/race_clean_runs.sh"; echo "cwd after: $PWD"; echo "CLEAN: ${CLEAN[*]}" )
sleep 1
[ -e "$TREE/calls.txt" ] && echo "FAIL: sourcing started something" || echo "sourcing started nothing"
ls "$TREE/experiments/results" | wc -l | xargs echo "log files after sourcing:"

echo "--- executed (from another directory):"
( cd / && bash "$TREE/experiments/race_clean_runs.sh" )
sleep 2
cat "$TREE/calls.txt"
ls "$TREE/experiments/results"
