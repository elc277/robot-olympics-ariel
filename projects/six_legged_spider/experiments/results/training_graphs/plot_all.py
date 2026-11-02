"""The whole research on one axis: every stored run in the order it was started (all_runs.json)."""
import json, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "experiments/results/training_graphs/"
d = [r for r in json.load(open(OUT + "all_runs.json")) if "skip" not in r]
d.sort(key=lambda r: (r["born"], r["gens"]))
# a -forever copy repeats its source's history: count only the new generations
x = 0
for r in d:
    prev = [s for s in d if len(s["hist"]) < len(r["hist"]) and r["hist"][:len(s["hist"])] == s["hist"]]
    skip = max((len(s["hist"]) for s in prev), default=0)
    r["new"] = r["hist"][skip:]; r["x0"] = x; x += len(r["new"]); r["x1"] = x
TOTAL = x
C = {"default": "#0072B2", "noslew": "#D55E00", "stiff": "#009E73"}
L = {"default": "Default motor, with our speed limit", "noslew": "Default motor, no speed limit", "stiff": "Stiff servo model (assumed, closest to the real servo)"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=9); ax.set_xlim(-800, TOTAL * 1.01)
def dates(ax, y):
    seen = set()
    for lab, day in (("30 Sep", "30 Sep"), ("13 Oct", "13 Oct"), ("14 Oct", "14 Oct"), ("29 Oct", "29 Oct"), ("30 Oct", "30 Oct"), ("31 Oct", "31 Oct")):
        hit = [r for r in d if time.strftime("%d %b", time.localtime(r["born"])) == day]
        if hit:
            xx = hit[0]["x0"]; ax.axvline(xx, color="#d0d0d0", lw=0.8, zorder=0)
            ax.text(xx + 120, y - (0.055 * y if lab == "30 Oct" else 0), lab, color=MUTED, fontsize=8, va="top")
# fitness
fig, ax = plt.subplots(figsize=(13, 6), dpi=140); style(ax)
for r in d:
    if r["new"]:
        ax.plot(range(r["x0"], r["x1"]), r["new"], color=C[r["kind"]], lw=1.1, alpha=0.9, solid_capstyle="butt")
ax.set_ylim(-3, 19); dates(ax, 18.8)
for k in C: ax.plot([], [], color=C[k], lw=2.2, label=L[k])
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, fontsize=9, labelcolor=INK, columnspacing=1.4)
fig.suptitle("Fitness across the whole research: every run starts again, so read each line's own rise", x=0.055, y=0.975, ha="left", fontsize=14, fontweight="bold", color=INK)
ax.set_title(f"{len(d)} runs, {TOTAL:,} generations, in the order started; one line per run. Scoring changed over time (rules, floors, courses, motor),\nso heights are comparable only within a run. Scores below -3 are cut off.", loc="left", fontsize=10, color=MUTED, pad=26)
ax.set_xlabel("Generations, added up across all runs", color=MUTED); ax.set_ylabel("Best fitness so far in that run (m)", color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT + "whole_research_fitness.png"); plt.close(fig)
# time
fig, axes = plt.subplots(2, 1, figsize=(13, 9), dpi=140, sharex=True, gridspec_kw=dict(hspace=0.16)); TOP = 31
for ax, key, title in ((axes[0], "flat", "On the flat floor (x along the top = did not finish in 30 s)"), (axes[1], "race", "On the race course (mat, cardboard, grass with the 10 degree ramp); built 30 Oct, older gaits tested on it untrained")):
    style(ax); ax.set_ylim(0, 33); ax.set_yticks([0, 5, 10, 15, 20, 25, 30]); ax.set_ylabel("Time to 3 m (s)", color=MUTED)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold"); dates(ax, 32.7)
    for k in C:
        pts = [r for r in d if r["kind"] == k]
        fin = [r for r in pts if r[key] is not None]
        ok = [r for r in fin if r["flat_body"] >= .02 and (r["flat_legs"] is None or r["flat_legs"] >= .01)] if key == "flat" else fin
        ax.scatter([r["x1"] for r in fin], [r[key] for r in fin], s=16, color=C[k], alpha=0.55, linewidth=0, zorder=3)
        ax.scatter([r["x1"] for r in pts if r[key] is None], [TOP] * sum(r[key] is None for r in pts), s=12, marker="x", color=C[k], alpha=0.5, linewidth=0.8, zorder=2)
        b, xs, ys = None, [], []
        for r in fin:
            if b is None or r[key] < b:
                if b is not None: xs.append(r["x1"]); ys.append(b)
                b = r[key]; xs.append(r["x1"]); ys.append(b)
        if xs:
            xs.append(TOTAL); ys.append(b); ax.plot(xs, ys, color=C[k], lw=2, zorder=4, label=L[k])
            ax.annotate(f"{b:.1f} s", (TOTAL, b), xytext=(4, {"default": -9, "noslew": 3, "stiff": 2}[k] if key == "race" else (-3 if k != "stiff" else 2)), textcoords="offset points", color=INK, fontsize=9, fontweight="bold", annotation_clip=False)
    ax.axhline(5.8, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1); ax.text(TOTAL * 0.002, 6.0, "5.8 s, other team, as recalled: linoleum, default motor", color=INK, fontsize=8.5)
axes[0].legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.86), ncol=1, fontsize=9, labelcolor=INK)
axes[1].set_xlabel("Generations, added up across all runs (a dot is one run's final best gait; a thick line is the fastest so far)", color=MUTED)
fig.suptitle("Time to 3 m across the whole research: 19 s down to 5.4 s on the default motor, about 3 s on the stiff model", x=0.055, y=0.97, ha="left", fontsize=13, fontweight="bold", color=INK)
fig.savefig(OUT + "whole_research_time.png", bbox_inches="tight"); plt.close(fig)
print(len(d), TOTAL)
for k in C:
    for key in ("flat", "race"):
        f = [r for r in d if r["kind"] == k and r[key] is not None]
        if f:
            m = min(f, key=lambda r: r[key]); print(k, key, "best", round(m[key], 2), m["run"], "| finishers", len(f), "of", sum(r["kind"] == k for r in d))
c = [r for r in d if r["flat"] is not None][:3]; print([(r["run"], r["flat"]) for r in c])
