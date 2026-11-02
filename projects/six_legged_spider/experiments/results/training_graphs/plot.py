"""Two charts of race-clean-legs, from history.csv and champions.json (run champions.py first)."""
import csv, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, INK, MUTED, GRID = "#0072B2", "#D55E00", "#1f1f1f", "#6b6b6b", "#e6e6e6"
OUT = "experiments/results/training_graphs/"
RUNS = [("runs/race-clean-legs-forever", "main"), ("runs/race-clean-legs-forever-b1", "b1"), ("runs/race-clean-legs-forever-b2", "b2")]
hist = {t: list(csv.DictReader(open(r + "/history.csv"))) for r, t in RUNS}
off = {"main": 0, "b1": len(hist["main"]), "b2": len(hist["main"]) + len(hist["b1"])}
col = {"main": BLUE, "b1": ORANGE, "b2": ORANGE}
lab = {"main": "Main search", "b1": "Restarted searches, from the best gait", "b2": None}
champs = json.load(open(OUT + "champions.json"))
def base(title, sub, ylabel):
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=140)
    fig.suptitle(title, x=0.075, y=0.975, ha="left", fontsize=14, fontweight="bold", color=INK)
    ax.set_title(sub, loc="left", fontsize=10, color=MUTED, pad=10)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_xlabel("Generations, added up across the searches", color=MUTED, fontsize=10)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    for t in ("b1", "b2"):
        ax.axvline(off[t], color="#bdbdbd", lw=1, ls=(0, (3, 3)))
    return fig, ax
# 1 fitness
fig, ax = base("Fitness climbed to +16.31, then stopped improving",
               "race-clean-legs, best validated score so far, stiff servo model.\nEach restart is scored on new validation courses, so its scores do not compare with the main search.",
               "Fitness (m, after penalties)")
for t, rows in hist.items():
    x = [off[t] + int(r["generation"]) for r in rows]; y = [float(r["champion"]) for r in rows]
    ax.step(x, y, where="post", color=col[t], lw=2, label=lab[t])
last = hist["main"][-1]
ax.annotate("+16.31", (off["b1"] - 1, float(last["champion"])), xytext=(-6, 6), textcoords="offset points", ha="right", color=INK, fontsize=10, fontweight="bold")
ax.legend(frameon=False, loc="lower center", fontsize=9, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT + "fitness_over_generations.png"); plt.close(fig)
# 2 time
fig, ax = base("Time to 3 m has not improved: training made the gait cleaner instead",
               "race-clean-legs, each best gait when it was found: median of the same 12 race courses, stiff servo model.\nA dot is a new best gait. All searches are timed on the same courses, so these do compare.",
               "Time to 3 m (s), lower is faster")
for t in ("main", "b1", "b2"):
    pts = [c for c in champs if c["run"] == t and c.get("median") is not None]
    x = [off[t] + c["gen"] for c in pts] ; y = [c["median"] for c in pts]
    x2 = [off[t] + len(hist[t]) - 1]
    ax.step(x + x2, y + [y[-1]], where="post", color=col[t], lw=2, label=lab[t], zorder=2)
    ax.scatter(x, y, s=26, color=col[t], edgecolor="white", linewidth=1, zorder=3)
final = [c for c in champs if c["run"] == "main"][-1]
ax.annotate(f"{final['median']:.2f} s, current best", (off["main"] + final["gen"], final["median"]), xytext=(6, 10), textcoords="offset points", ha="left", color=INK, fontsize=10, fontweight="bold")
ax.set_ylim(3.2, 4.5)
ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT + "time_over_generations.png"); plt.close(fig)
