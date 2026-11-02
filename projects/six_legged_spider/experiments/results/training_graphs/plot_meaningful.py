"""Three charts that each answer one question. Data: all_runs.json, champions.json, real_servo_bands.json."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "experiments/results/training_graphs/"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, GREEN, PALE = "#0072B2", "#D55E00", "#009E73", "#a9c9e0"
runs = {r["run"]: r for r in json.load(open(OUT + "all_runs.json")) if "skip" not in r}
def clean(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, length=0, labelsize=10)
# 1 what made it faster
steps = [("flat-short", "First gait: short legs, 90 degree knee", "30 Sep"),
         ("flat-long_thigh", "Longer thigh", "30 Sep"),
         ("speed-ariel-knee45-spine1", "45 degree knee, wider leg spacing", "13 Oct"),
         ("speed-ariel-knee45-thigh1-spine1", "Thigh brick added back", "13 Oct"),
         ("speed-ariel-knee45-thigh2-spine2-seed1", "Bigger body: 2 thigh, 2 spine bricks", "13 Oct"),
         ("race24-legs-forever", "Neural network tried on the same body", "14 Oct"),
         ("noslew/hard-noslew", "Our speed limit removed, then hardened", "31 Oct")]
fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=140); clean(ax, "x")
vals = [runs[r]["flat"] for r, _, _ in steps]; names = [f"{n}  ({d})" for _, n, d in steps]
ys = list(range(len(steps)))[::-1]
ax.barh(ys, vals, color=[ORANGE if i == len(steps) - 1 else BLUE for i in range(len(steps))], height=0.62)
for i, (y, v) in enumerate(zip(ys, vals)):
    gain = "" if i == 0 else f"   {vals[i-1]-v:+.1f} s faster".replace("+", "") if vals[i-1] > v else ""
    ax.text(v + 0.2, y, f"{v:.1f} s", va="center", color=INK, fontsize=11, fontweight="bold")
    ax.text(v + 1.75, y, gain, va="center", color=MUTED, fontsize=10)
ax.set_yticks(ys); ax.set_yticklabels(names, color=INK, fontsize=10); ax.set_xlim(0, 23); ax.set_xlabel("Time to 3 m on the flat floor (s)", color=MUTED)
fig.suptitle("The body and removing our own speed limit gave most of the speed", x=0.01, y=0.975, ha="left", fontsize=15, fontweight="bold", color=INK)
fig.text(0.01, 0.905, "ARIEL's default motor. Each bar is the best stored run at that step. One run per bar, so small gaps may be luck, and more than one thing changed at some steps.", fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(OUT + "1_what_made_it_faster.png"); plt.close(fig)
# 2 speed against the rules
ch = [c for c in json.load(open(OUT + "champions.json")) if c["run"] == "main" and c.get("median")]
fig, ax = plt.subplots(figsize=(11, 6.2), dpi=140); clean(ax, "both")
xs = [c["clean"] for c in ch]; ys = [c["median"] for c in ch]
ax.scatter(xs, ys, c=range(len(ch)), cmap="Blues", vmin=-6, vmax=len(ch), s=46, edgecolor="white", linewidth=0.8, zorder=2)
g = {c["gen"]: c for c in ch}
for gen, txt, off in ((0, "Start of the clean-score\nrun (generation 0)", (10, -22)), (1139, "race-clean-legs now\n(generation 1139)", (10, 10))):
    ax.annotate(txt, (g[gen]["clean"], g[gen]["median"]), xytext=off, textcoords="offset points", color=INK, fontsize=10, fontweight="bold" if gen else "normal", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
others = [(0, 3.15, "race-ds-legs (old score)", BLUE, (10, -4)), (7, 4.17, "race-clean-cpg-short", ORANGE, (10, -4)), (9, 4.32, "race-clean-cpg-24 (1 of 12 did not finish)", GREEN, (10, 0))]
for x, y, t, c, off in others:
    ax.scatter([x], [y], s=80, color=c, marker="D", edgecolor="white", linewidth=1, zorder=3); ax.annotate(t, (x, y), xytext=off, textcoords="offset points", color=INK, fontsize=10, va="center")
ax.axvspan(11.5, 12.4, ymin=0, ymax=0.32, color=GREEN, alpha=0.1, zorder=0); ax.text(11.95, 3.08, "Goal:\nfast and\nclean", ha="center", va="bottom", color=GREEN, fontsize=10, fontweight="bold")
ax.set_xlim(-0.5, 12.4); ax.set_ylim(3.0, 4.6); ax.set_xticks(range(13))
ax.set_xlabel("Race courses where both rules are kept up to 3 m, out of 12 (more is better)", color=MUTED); ax.set_ylabel("Median time to 3 m (s), lower is faster", color=MUTED)
fig.suptitle("Keeping the rules costs about half a second, and no gait is fully clean yet", x=0.01, y=0.975, ha="left", fontsize=15, fontweight="bold", color=INK)
fig.text(0.01, 0.915, "Race course, stiff servo model. Each round dot is one of race-clean-legs' best gaits, darker is later in training. Diamonds are other gaits.", fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.91)); fig.savefig(OUT + "2_speed_against_rules.png"); plt.close(fig)
# 3 weaker servo
b = json.load(open(OUT + "real_servo_bands.json"))
order = ["Datasheet", "Torque 1.2", "Speed 4.5", "Gearbox", "Torque 1.0", "Speed 3.5", "Gearbox, 1.0", "Torque 0.8", "Gearbox, 1.0, speed 4.5"]
label = {"Datasheet": "As the datasheet says (1.32 N m, 5.82 rad/s)", "Torque 1.2": "Torque 1.2 N m", "Speed 4.5": "Top speed 4.5 rad/s", "Gearbox": "Gearbox inertia and friction added", "Torque 1.0": "Torque 1.0 N m", "Speed 3.5": "Top speed 3.5 rad/s", "Gearbox, 1.0": "Gearbox, torque 1.0 N m", "Torque 0.8": "Torque 0.8 N m", "Gearbox, 1.0, speed 4.5": "Gearbox, 1.0 N m, 4.5 rad/s"}
G = [("race-clean-legs-forever", "race-clean-legs (network)", BLUE, "o", -0.2), ("race-clean-cpg-short-forever", "race-clean-cpg-short", ORANGE, "s", 0), ("race-clean-cpg-24-forever", "race-clean-cpg-24", GREEN, "D", 0.2)]
fig, ax = plt.subplots(figsize=(12, 7), dpi=140); clean(ax, "x")
Y = {c: len(order) - 1 - i for i, c in enumerate(order)}
for run, name, col, mk, dy in G:
    for case in order:
        r = next(x for x in b if x["run"] == run and x["case"] == case)
        y = Y[case] + dy
        if r["median"] is None:
            ax.text(15.1, y, "none finished", color=col, fontsize=9, va="center", ha="right"); continue
        ax.scatter([r["median"]], [y], color=col, marker=mk, s=60, edgecolor="white", linewidth=0.8, zorder=3, label=name if case == "Datasheet" else None)
        if r["finished"] < 12: ax.text(r["median"] + 0.17, y, f"{r['finished']}/12 finish", color=col, fontsize=8.5, va="center")
ax.axvline(5.8, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1); ax.text(5.87, len(order) - 0.45, "5.8 s, other team (default motor, so only a rough guide)", color=INK, fontsize=9)
ax.set_yticks([Y[c] for c in order]); ax.set_yticklabels([label[c] for c in order], color=INK, fontsize=10); ax.set_xlim(2.5, 15.2); ax.set_ylim(-0.6, len(order) - 0.2)
ax.set_xlabel("Median time to 3 m on 12 race courses (s), finishers only, gaits not retrained", color=MUTED)
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.93), fontsize=10, labelcolor=INK)
fig.suptitle("If the real servo is weaker, the short CPG keeps finishing while the others start to fail", x=0.01, y=0.975, ha="left", fontsize=15, fontweight="bold", color=INK)
fig.text(0.01, 0.925, "Simulation only: guesses at what the real servo could be, weakest at the bottom. All 12 courses finish unless marked (limit 15 s).", fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT + "3_if_the_servo_is_weaker.png"); plt.close(fig)
