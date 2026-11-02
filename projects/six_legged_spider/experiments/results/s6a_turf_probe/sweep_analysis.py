"""Tables of the sweep: each cell (champion, order, treatment) is a distribution
of 7 rollouts over the turf friction (the same 7 values in every treatment).

A cell reads ``k/7 med [min-max]`` (finishers' 3 m times) or ``0/7 (far m)``
(median furthest core position). The design's S6a rule (DNF, or > 0.5 s, or a
rule) is applied only to differences outside the control's own spread:
  dnf   |k_t - k_c| >= 3 (assumption: the threshold; 7/7 vs 4/7 is the smallest
        change a friction perturbation alone did not produce on the quiet cells)
  time  both k >= 4, |median difference| > 0.5 s AND the treatment's median
        outside the control's finisher range
  rule  both k >= 4, the treatment's median body_too_low / legs_too_close
        outside the control's range by more than 1 point (a stalled gait's rule
        numbers describe its posture, not the surface: reported apart)
"""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECIDING = ("fast-l-robust", "race24-cpg", "race24-legs-forever")
CHAMPS = (*DECIDING, "course-fl", "course-legs")


def load(tag):
    cells = {}
    for r in json.load(open(HERE / f"{tag}.json")):
        cells.setdefault((r["champion"], r["order_name"], r["pile"]), []).append(r)
    return cells


class Cell:
    def __init__(self, rows):
        assert len(rows) == 7, len(rows)
        self.rows = rows
        self.t = [r["time_to_3m"] for r in rows if r["time_to_3m"] is not None]
        self.k = len(self.t)
        self.far = [r["max_along_m"] for r in rows]
        self.body = [100 * r["body_too_low"] for r in rows]
        self.legs = [100 * r["legs_too_close"] for r in rows]
        self.med = st.median(self.t) if self.t else None
        self.lo = min(self.t) if self.t else None
        self.hi = max(self.t) if self.t else None

    def text(self):
        if self.k == 0:
            return f"0/7 ({st.median(self.far):.2f} m)"
        return f"{self.k}/7 {self.med:.2f} [{self.lo:.2f}-{self.hi:.2f}]"


def verdict(c, t):
    out = []
    if abs(t.k - c.k) >= 3:
        out.append(f"dnf {c.k}/7->{t.k}/7")
    if c.k >= 4 and t.k >= 4:
        d = t.med - c.med
        if abs(d) > 0.5 and not (c.lo <= t.med <= c.hi):
            out.append(f"time {d:+.2f} s")
        for name, a, b in (("body", c.body, t.body), ("legs", c.legs, t.legs)):
            m = st.median(b)
            if m > max(a) + 1 or m < min(a) - 1:
                out.append(f"{name} {st.median(a):.1f}->{m:.1f} %")
    return out


def table(cells, treatments, orders=("nominal", "mat-first"), champs=CHAMPS):
    head = "| champion | order | " + " | ".join(treatments) + " |"
    lines = [head, "|---|---|" + "---|" * len(treatments)]
    for c in champs:
        for o in orders:
            parts = [Cell(cells[(c, o, t)]).text() for t in treatments]
            lines.append(f"| {c} | {o} | " + " | ".join(parts) + " |")
    return "\n".join(lines)


def fires(cells, control, treatment, orders=("nominal", "mat-first"), champs=CHAMPS):
    out = []
    for c in champs:
        for o in orders:
            v = verdict(Cell(cells[(c, o, control)]), Cell(cells[(c, o, treatment)]))
            if v:
                out.append(f"{c} {o}: {', '.join(v)}")
    return out


def main(tag="compare", noramp_tag="compare_noramp", path="sweep_tables.md"):
    cells = load(tag)
    noramp = load(noramp_tag)
    has_h = ("fast-l-robust", "nominal", "H6") in cells
    out = []
    w = out.append
    for suffix, name in (("", "PYRAMIDAL (the runs' solver; soft and layered rows carry the friction-row creep)"),
                         ("-e", "ELLIPTIC, impratio 100 (hard friction rows; every contact changes solver)")):
        ctl = "rigid" + suffix
        s = suffix
        w(f"\n## {name}\n")
        w("### 2 x 2 at the real thickness (top 14 mm; S6 = the physically consistent row)\n")
        w(table(cells, [ctl, "R6" + s, "S0p6" + s, "S6" + s]))
        w("\n### 2 x 2 at the superseded 20 mm upper what-if (top 28 mm)\n")
        w(table(cells, [ctl, "R20" + s, "S0p20" + s, "S20" + s]))
        w("\n### Rigid height sweep (probe raise; spawn fixed)\n")
        w(table(cells, [ctl, "R2" + s, "R3" + s, "R4" + s, "R6" + s, "R12" + s, "R20" + s]))
        if has_h:
            w("\n### Project-code turf height (H; nominal order: the spawn moves too) and the spawn alone\n")
            w(table(cells, ["H6" + s, "H7" + s, ctl, "H9" + s, "H10" + s, "spawn2" + s, "spawn6" + s, "R6s" + s]))
        w("\n### Layered (real 6 mm; superseded 20 mm)\n")
        w(table(cells, [ctl, "L6" + s, "L20a" + s, "L20b" + s]))
        w("\n### Ramp parked (the same steps on flat ground)\n")
        w(table(noramp, [ctl, "R6" + s, "S0p6" + s, "S6" + s, "R20" + s, "S20" + s], orders=("nominal-noramp", "mat-first-noramp")))
        w("\n### The design's rule, outside the control's own spread (control = %s)\n" % ctl)
        for t in ("R2", "R3", "R4", "R6", "R12", "R20", "H6", "H7", "H9", "H10", "spawn2", "spawn6", "R6s", "S0p6", "S6", "S0p20", "S20", "L6", "L20a", "L20b"):
            if (CHAMPS[0], "nominal", t + s) not in cells:
                continue
            f = fires(cells, ctl, t + s)
            w(f"- **{t}{s}**: " + ("; ".join(f) if f else "none"))
        w("\n### Same, ramp parked\n")
        for t in ("R6", "S0p6", "S6", "R20", "S20"):
            f = fires(noramp, ctl, t + s, orders=("nominal-noramp", "mat-first-noramp"))
            w(f"- **{t}{s}**: " + ("; ".join(f) if f else "none"))
        w("\n### Softening a raised turf (soft raised vs rigid raised at the same height)\n")
        for a, b in (("R6", "S6"), ("R20", "S20")):
            f = fires(cells, a + s, b + s)
            w(f"- **{b}{s} vs {a}{s}**: " + ("; ".join(f) if f else "none"))
    w("\n## Solver change alone (rigid vs rigid-e)\n")
    f = fires({**cells, **{(c, o, "x"): cells[(c, o, "rigid-e")] for c in CHAMPS for o in ("nominal", "mat-first")}}, "rigid", "x")
    w("; ".join(f) if f else "none")
    w("\n## Control spread (rule numbers, finishers' range, %)\n")
    w("| champion | order | solver | k | times | body % min-max | legs % min-max |\n|---|---|---|---|---|---|---|")
    for c in CHAMPS:
        for o in ("nominal", "mat-first"):
            for ctl in ("rigid", "rigid-e"):
                x = Cell(cells[(c, o, ctl)])
                w(f"| {c} | {o} | {ctl} | {x.k}/7 | {x.text()} | {min(x.body):.1f}-{max(x.body):.1f} | {min(x.legs):.1f}-{max(x.legs):.1f} |")
    w("\n## Where they stop (median furthest core position, m; ramp foot at 1.0 nominal, 2.0 mat-first)\n")
    w(far_table(cells))
    text = "\n".join(out) + "\n"
    (HERE / path).write_text(text)
    print(text)


def far_table(cells):
    ts = ["rigid", "R2", "R3", "R4", "R6", "R12", "R20", "S6", "S20", "rigid-e", "R6-e", "R20-e", "S6-e", "S20-e"]
    lines = ["| champion | order | " + " | ".join(ts) + " |", "|---|---|" + "---|" * len(ts)]
    for c in CHAMPS:
        for o in ("nominal", "mat-first"):
            lines.append(f"| {c} | {o} | " + " | ".join(f"{st.median(Cell(cells[(c, o, t)]).far):.2f}" for t in ts) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
    main("compare_arrival", "compare_noramp_arrival", "sweep_tables_arrival.md")
