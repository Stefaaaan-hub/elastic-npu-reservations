"""Draws Fig. 1 from figure.json, which evaluate.py writes. Needs matplotlib.

    python scripts/fig1.py [--data results/figure.json] [--out results/fig1.pdf]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

from npusim.drone import INSPECTION, OBSTACLE, PERIOD_US, PERSON

COLOR = {PERSON: "#257de0", OBSTACLE: "#f47230", INSPECTION: "#00b894"}
TINT = {PERSON: "#bcd8f7", OBSTACLE: "#fcd3bf", INSPECTION: "#b3eadf"}
NAME = {PERSON: "Person", OBSTACLE: "Obstacle", INSPECTION: "Inspection"}
INK, SOFT, GRID = "#191919", "#555555", "#c2c2c2"
PERIOD_MS = PERIOD_US / 1000

plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42,
    "axes.linewidth": 0.5, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "hatch.linewidth": 0.5})


def bare(ax, *keep):
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(side in keep)


def budgets(ax, d):
    """Stacked budgets of one mission: two constant minima, on top the elastic share."""
    end = d["horizon_us"] / 1e6
    minimum = {who: d["levels_us"][who][0] / 1000 for who in (PERSON, OBSTACLE)}
    gap = 0.16                                       # white line between touching areas
    low = 0.0
    for who in (PERSON, OBSTACLE):
        ax.fill_between([0, end], low + gap, low + minimum[who] - gap, color=TINT[who], lw=0)
        ax.text(end / 2, low + minimum[who] / 2, f"{NAME[who]} detection: minimum",
                ha="center", va="center")
        low += minimum[who]
    times = sorted({t for t, _, _ in d["budgets"]})
    held = {}
    for t, nxt in zip(times, [*times[1:], d["horizon_us"]]):
        held.update({who: b / 1000 for u, who, b in d["budgets"] if u == t})
        top = low
        for who in (PERSON, OBSTACLE, INSPECTION):
            extra = held[who] - minimum.get(who, 0)
            if extra < 0.01:
                continue
            ax.fill_between([t / 1e6 + 0.06, nxt / 1e6 - 0.06], top + gap, top + extra - gap,
                            color=COLOR[who], lw=0)
            ax.text((t + nxt) / 2e6, top + extra / 2, NAME[who], ha="center",
                    va="center_baseline", color="white", weight="bold")
            top += extra
    ax.axhline(PERIOD_MS, color=SOFT, lw=0.6, ls=(0, (4, 2.5)))
    for a, b, s in d["phases"]:
        ax.text((a + b) / 2e6, PERIOD_MS + 0.8, s, ha="center", va="bottom", style="italic")
        if a:
            ax.plot([a / 1e6] * 2, [PERIOD_MS + 0.6, PERIOD_MS + 3.6], color=SOFT, lw=0.5,
                    clip_on=False)
    ax.set(xlim=(0, end), ylim=(0, PERIOD_MS + 0.2), yticks=(0, 10, 22.2),
           yticklabels=("0", "10", "22.2"))
    ax.set_ylabel("Budget (ms)")
    ax.tick_params(axis="x", length=0, labelbottom=False)
    bare(ax, "left")


def escalations(ax, d):
    """One mark per escalation: up when completed, down (gray) when dropped."""
    rows = {PERSON: 1.0, OBSTACLE: 0.0}
    for t, who, done in d["escalations"]:
        y = rows[who]
        ax.plot([t / 1e6] * 2, [y, y + 0.40] if done else [y - 0.05, y - 0.30],
                color=COLOR[who] if done else "#8a8a8a", lw=0.55, solid_capstyle="butt")
    end = d["horizon_us"] / 1e6
    for who, y in rows.items():
        ax.plot([0, end], [y - 0.025] * 2, color=GRID, lw=0.5, zorder=0)
    ax.set(xlim=(0, end), ylim=(-0.38, 1.48), xticks=range(0, int(end) + 1, 10),
           yticks=[1.05, 0.05], yticklabels=["Person", "Obstacle"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Time in mission (s)")
    bare(ax, "bottom")


def schedule(ax, d):
    """Segments on the NPU around one change of situation."""
    lane = {PERSON: 1.12, OBSTACLE: 0.0}
    ms = lambda t: (t - d["switch_us"]) / 1000
    for k in range(-3, 4):
        ax.plot([k * PERIOD_MS] * 2, [-0.36, 1.98], color=INK if k == 0 else GRID,
                lw=0.9 if k == 0 else 0.5, zorder=0)
    segments = [s for s in d["segments"] if s[2] in lane]
    for a, b, who, stage, _, _ in segments:
        ax.barh(lane[who], ms(b) - ms(a) - 0.14, left=ms(a) + 0.07, height=0.44,
                color=(TINT, COLOR)[stage][who], lw=0)
    # the start rule suspends a server that still has work: last segment in the period
    period = lambda t: (t - d["switch_us"]) // PERIOD_US
    jobs = {}
    for a, b, who, stage, index, release in segments:
        jobs.setdefault((who, release), []).append((a, b, stage, index))
    for (who, release), segs in jobs.items():
        for k in {period(a) for a, *_ in segs}:
            a, b, stage, index = max(x for x in segs if period(x[0]) == k)
            finished = (stage == 1 and index == 19) or (stage == 0 and index == 12)
            if not finished:
                ax.plot(ms(b), lane[who] + 0.31, marker="v", ms=2.6, color=INK, mew=0)
        large = [x for x in segs if x[2] == 1]
        if large:
            done = max(large)[3] == 19
            starts = [period(x[0]) for x in large]
            main_period = max(set(starts), key=starts.count)
            ax.text(main_period * PERIOD_MS + 1.0, lane[who] + 0.44,
                    "completed" if done else "dropped", ha="left", va="bottom",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    held = {t: {} for t in (-3, 0)}
    for t, who, budget in d["budgets"]:
        for k in held:
            if t <= d["switch_us"] + k * PERIOD_US:
                held[k][who] = budget / 1000
    for k in held:
        for who, y in lane.items():
            ax.text(k * PERIOD_MS + 1.0, y + 0.44, f"{held[k][who]:.1f} ms", ha="left", va="bottom",
                    color=SOFT)
    ax.text(-1.5 * PERIOD_MS, 2.04, "transit", ha="center", va="bottom", style="italic")
    ax.text(1.5 * PERIOD_MS, 2.04, "approach", ha="center", va="bottom", style="italic")
    ax.set(xlim=(-3 * PERIOD_MS - 0.4, 3 * PERIOD_MS + 0.4), ylim=(-0.36, 2.34),
           yticks=[1.12, 0], yticklabels=["Person", "Obstacle"],
           xticks=[k * PERIOD_MS for k in range(-3, 4)],
           xticklabels=["\u221266.7", "\u221244.4", "\u221222.2", "0", "22.2", "44.4", "66.7"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Time from the change of budgets (ms)")
    bare(ax, "bottom")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("results/figure.json"))
    ap.add_argument("--out", type=Path, default=Path("results/fig1.pdf"))
    a = ap.parse_args()
    d = json.loads(a.data.read_text())
    fig = plt.figure(figsize=(7.16, 2.0))
    left = fig.add_gridspec(2, 1, left=0.068, right=0.530, top=0.895, bottom=0.165,
                            height_ratios=(1.95, 1), hspace=0.10)
    right = fig.add_gridspec(1, 1, left=0.612, right=0.984, top=0.985, bottom=0.165)
    a1, a2, b = (fig.add_subplot(left[0]), fig.add_subplot(left[1]), fig.add_subplot(right[0]))
    budgets(a1, d)
    escalations(a2, d)
    schedule(b, d)
    fig.text(0.004, 0.985, "(a)", weight="bold", va="top", fontsize=8.5)
    fig.text(0.556, 0.985, "(b)", weight="bold", va="top", fontsize=8.5)
    fig.savefig(a.out, metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
