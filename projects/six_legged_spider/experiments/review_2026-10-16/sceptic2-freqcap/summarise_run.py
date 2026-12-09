"""Print the champion's frequency (under the patched 4 Hz range) and fitness of a scratch run."""
import csv
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
cap = float(sys.argv[2])
b = json.loads((run / "best.json").read_text())
g = b["genome"]
f = 0.2 + (g[0] + 1) / 2 * (cap - 0.2)
duty = 0.35 + (g[1] + 1) / 2 * 0.45
print(f"{run.name}: fitness {b['fitness']:.3f} (training best {b.get('best_training_fitness')}, gen {b.get('best_training_generation')}),"
      f" generations {b.get('generations_completed')}, frequency gene {g[0]:+.3f} -> {f:.3f} Hz (cap {cap}), duty {duty:.3f}")
names = b.get("gene_names") or []
hips = [(n, round(0.0 + (v + 1) / 2 * 1.3, 3)) for n, v in zip(names, g) if n.startswith("hip_amp")]
print("  hip amplitudes (rad):", hips)
print("  per-terrain:", {k: round(v["fitness"], 2) for k, v in b["terrains"].items()} if isinstance(b.get("terrains"), dict) else b.get("terrains"))
rows = list(csv.DictReader((run / "history.csv").open()))
if rows:
    keys = [k for k in rows[0] if "freq" in k.lower() or "champion" in k.lower() or "best" in k.lower()]
    print("  history columns:", list(rows[0].keys())[:12])
    for r in rows[::max(1, len(rows) // 6)] + [rows[-1]]:
        print("   ", {k: r[k] for k in list(r)[:6]})
