# Weak-servo overnight (1-2 Nov 2026)

`times.py` times every gait of `experiments/weak_servo_overnight.sh` on the 12 held-out race courses
(`heldout.race_scenarios()`, seed 2029), rules judged up to the 3 m line; `own_servo.json` holds each gait under
its own servo, `across_servos.json` the leaders and the clean-score parents across servo models. Numbers and
reading: METHODOLOGY 9.20. Rerun: `uv run python experiments/results/weak_servo/times.py` (1 minute, 14 cores).
