"""Figures for the extended study (vector PDF, single-column width).

fig_tradeoff.pdf     S3: false demotions of an in-SLO operator vs detection
                     latency, one line per detector as its threshold sweeps.
fig_trajectories.pdf Authority rung over time for one seed of a step-degrading
                     operator under 2% adjudication noise: the asymmetric
                     ladder vs a symmetric ladder vs a memoryless g(B).

Palette: the first three slots of the reference categorical palette (validated
all-pairs for CVD); every series also carries a marker and a line style so
the figures survive grayscale print.

Run:  python examples/extended_figures.py   (after extended_study.py)
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

from autonomy_budget.ladder import RUNG_NAMES
from autonomy_budget.sim import SimParams, Operator, run_sim, REGIME_AEB, REGIME_MEMORYLESS

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "figures")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "legend.frameon": False, "legend.fontsize": 7,
})


def tradeoff():
    s3 = json.load(open(os.path.join(RES, "extended_study.json")))["S3"]
    series = [
        ("AEB (severity budget)", "AEB fb=", BLUE, "o", "-"),
        ("count budget", "count fb=", ORANGE, "s", "--"),
        ("CUSUM", "CUSUM h=", AQUA, "^", ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), constrained_layout=True)
    for ax, key, title in ((axes[0], "latency_030", "large shift (p 0.01 → 0.30)"),
                           (axes[1], "latency_008", "small shift (p 0.01 → 0.08)")):
        for label, prefix, color, marker, ls in series:
            pts = [(v["false_demotions"]["mean"], v[key]["mean"], k)
                   for k, v in s3.items() if k.startswith(prefix) and v[key].get("n")]
            # collapse settings that produce the identical operating point
            uniq = {}
            for x, y, k in pts:
                uniq.setdefault((round(x, 3), round(y, 1)), k)
            pts = sorted(((x, y) for (x, y) in uniq), key=lambda p: (p[0], -p[1]))
            xs, ys = zip(*pts)
            ax.plot(xs, ys, ls=ls, color=color, lw=1.2, marker=marker, ms=3.5,
                    mec="white", mew=0.5, label=label)
        # the default operating point of the paper's AEB (fast-burn 10x)
        d = s3["AEB fb=10"]
        ax.annotate("default", (d["false_demotions"]["mean"], d[key]["mean"]),
                    xytext=(6, 6), textcoords="offset points", fontsize=6.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
        ax.set_title(title, fontsize=7, color=INK, pad=3)
        ax.grid(True, color=GRID, lw=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("detection latency (h)")
    axes[1].set_yscale("log")
    fig.supxlabel("false demotions per 180 d of an in-SLO operator (p = 0.02)", fontsize=7, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=6.5,
               handlelength=2.2, columnspacing=1.0)
    fig.savefig(os.path.join(OUT, "fig_tradeoff.pdf"))
    plt.close(fig)


def trajectories(seed=3):
    horizon, step_at = 4320, 1440
    op = Operator(0.01, step_at=step_at, step_to=0.30)
    base = dict(seed=seed, horizon=horizon, adjudication_noise=0.02)
    runs = [
        ("asymmetric ladder (AEB)", REGIME_AEB, {}, BLUE, "-"),
        ("symmetric ladder", REGIME_AEB, dict(promotion_window=72, require_evidence=False), ORANGE, "--"),
        ("memoryless g(B)", REGIME_MEMORYLESS, {}, AQUA, ":"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 2.6), sharex=True, constrained_layout=True)
    for ax, (label, regime, kw, color, ls) in zip(axes, runs):
        r = run_sim(op, regime, SimParams(**base, **kw))
        xs, ys, rung = [0], [3], 3
        for (t, _, new) in r.transitions:
            xs += [t / 24, t / 24]
            ys += [rung, new]
            rung = new
        xs.append(horizon / 24)
        ys.append(rung)
        ax.plot(xs, ys, color=color, lw=1.1, ls=ls)
        ax.axvline(step_at / 24, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.set_yticks([1, 2, 3])
        ax.set_yticklabels([RUNG_NAMES[1], RUNG_NAMES[2], RUNG_NAMES[3]], fontsize=6)
        ax.set_ylim(0.6, 3.4)
        ax.grid(True, axis="y", color=GRID, lw=0.4)
        ax.set_title(f"{label}: {len(r.transitions)} transitions, harm {r.harm:.1f}",
                     fontsize=6.8, color=INK, loc="left", pad=2)
    axes[1].text(step_at / 24 - 1.5, 0.75, "silent degradation", fontsize=6.3, color=MUTED, ha="right")
    axes[-1].set_xlabel("time (days)")
    fig.savefig(os.path.join(OUT, "fig_trajectories.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tradeoff()
    trajectories()
    print("wrote", OUT)
