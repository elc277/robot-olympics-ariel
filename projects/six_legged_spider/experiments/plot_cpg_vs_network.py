"""Slide chart: the CPG stops improving, the networks keep learning.

    .venv/bin/python experiments/plot_cpg_vs_network.py

Plots the champion fitness against generations of the best CPG seed
(``runs/cvn-cpg-seed1-800``) and of the two networks that are still training
(``runs/*-forever`` and their branches), and writes
``presentation_videos/cpg_vs_network.png``.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation_videos" / "cpg_vs_network.png"
# Categorical slots 1-3 of the dataviz reference palette (validated, light mode).
SERIES = [  # (label, lineage base name, colour)
    ("CPG (no gain after about 300 generations)", "cvn-cpg-seed1-800", "#2a78d6"),
    ("Network, tripod clocks", "cvn-legs-stand-diag-seed1-forever", "#eb6834"),
    ("Network, no clock, foot switches", "cvn-contact-diag-seed1-forever", "#1baf7a"),
]
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FINISHED = {"cvn-cpg-seed1-800"}  # stopped for good: drawn on to the right as a dashed line
LABEL_GAP = 0.22  # minimum vertical distance between end labels (fitness units)


def lineage_history(base: str) -> list[float]:
    """Best fitness so far after each generation of a run and its branches
    (``<base>-b1``, ``-b2``, ... continue where the previous one stopped)."""
    values: list[float] = []
    k = 0
    while (run := ROOT / "runs" / (base if k == 0 else f"{base}-b{k}")).exists():
        if (run / "history.csv").exists():
            with (run / "history.csv").open() as handle:
                for row in csv.DictReader(handle):
                    best = float(row["champion"])
                    values.append(max(best, values[-1]) if values else best)
        k += 1
    return values


def main() -> int:
    histories = {label: lineage_history(base) for label, base, _ in SERIES}
    if not all(histories.values()):
        print("error: a run in the chart has no history", file=sys.stderr)
        return 2
    end = max(len(h) for h in histories.values())
    plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    fig.patch.set_facecolor("white")
    ends = []  # (y, x, text) of each end label
    for label, base, colour in SERIES:
        history = histories[label]
        generations = range(1, len(history) + 1)
        ax.plot(generations, history, color=colour, linewidth=2.2, label=label,
                solid_capstyle="round")
        x = len(history)
        if base in FINISHED and x < end:  # it has stopped: show where it stays
            ax.plot([x, end], [history[-1]] * 2, color=colour, linewidth=1.6,
                    linestyle=(0, (2, 3)))
            x = end
        ends.append((history[-1], x, f"{history[-1]:.2f}", colour))
    ends.sort(reverse=True)  # from the top down, push each label below the one above it
    placed = []
    for y, _, text, colour in ends:
        y_text = min([y] + [p - LABEL_GAP for p in placed])
        placed.append(y_text)
        # A short key in the series colour, then the value in text ink.
        ax.plot([end * 1.01, end * 1.04], [y_text] * 2, color=colour, linewidth=2.2,
                solid_capstyle="round", clip_on=False)
        ax.text(end * 1.05, y_text, text, va="center", color=TEXT, fontsize=13,
                fontweight="bold", clip_on=False)
    ax.set_xlim(0, end * 1.0)
    ax.set_ylim(0, 4.4)
    ax.set_xlabel("Generations", color=MUTED)
    ax.set_ylabel("Fitness (about metres walked in 15 s)", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    legend = ax.legend(loc="lower right", frameon=False, fontsize=12)
    for text in legend.get_texts():
        text.set_color(TEXT)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"{OUT.relative_to(ROOT)}: " + ", ".join(
        f"{label} {histories[label][-1]:.3f} at gen {len(histories[label])}" for label, _, _ in SERIES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
