"""Figures for the v4 study, drawn only from the saved tables in analysis/."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "main"
AN = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "analysis" / "v4"
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "plots" / "v4"
BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"
NAMES = {"flan": "flan-t5-base", "qwen": "Qwen2.5-1.5B-Instruct"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "pdf.fonttype": 42, "axes.titlesize": 10, "axes.titleweight": "bold"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def forest(ax, labels, est, lo, hi, colors, fmt=".2f"):
    for i, (e, l, h, c) in enumerate(zip(est, lo, hi, colors)):
        ax.plot([l, h], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.plot(e, i, "o", color=c, ms=8, mec="white", mew=1.5)
        ax.text(h, i, "  " + format(e, fmt), va="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


au = pd.read_csv(AN / f"{SPLIT}_auroc.csv")
# The corrected file differs from the first analysis only in the H4 intervals (docs/STATS_VALIDATION_REPORT.md).
FIXED = ROOT / "analysis" / "v4_corrected" / f"{SPLIT}_primary.csv"
pr = pd.read_csv(FIXED if len(sys.argv) <= 2 and FIXED.exists() else AN / f"{SPLIT}_primary.csv")
po = pd.read_csv(AN / f"{SPLIT}_policy.csv")
tags = list(dict.fromkeys(au.model))

rows = [("nested", "Nested prefixes (proposed)"), ("subset", "Random subsets, same sizes"),
        ("perm", "Reordered passages"), ("sample", "Resampled answers"), ("token NLL", "Token NLL (no extra calls)"),
        ("NLI non-entailment", "NLI (no extra calls)")]
fig, axs = plt.subplots(1, len(tags), figsize=(3.6 * len(tags) + 1, 2.6), sharex=True, sharey=True, squeeze=False)
for ax, t in zip(axs[0], tags):
    d = au[(au.model == t) & (au.population == "answered")].set_index("score").loc[[r[0] for r in rows]]
    forest(ax, [r[1] for r in rows], d.auroc, d.lo, d.hi, [BLUE] + [GREY] * 5)
    ax.axvline(0.5, color=MUTED, lw=1, ls=":")
    ax.set(title=NAMES.get(t, t), xlabel="Error-detection AUROC (95% CI)")
save(fig, "fig1_auroc")

lab = {"H1 nested - subset": "H1: nested − random subsets", "H2 nested - perm": "H2: nested − reordered",
       "H3 nested - sample": "H3: nested − resampled", "H4 LR+nested - LR": "H4: added to single-depth model"}
fig, axs = plt.subplots(1, len(tags), figsize=(3.6 * len(tags) + 1, 2.0), sharex=True, sharey=True, squeeze=False)
for ax, t in zip(axs[0], tags):
    d = pr[pr.model == t]
    ax.axvspan(-0.03, 0.03, color="#efefef", lw=0)
    ax.axvline(0, color=MUTED, lw=1)
    forest(ax, [lab[c] for c in d.contrast], d["diff"], d.lo, d.hi, [BLUE] * len(d), fmt="+.3f")
    ax.set(title=NAMES.get(t, t), xlabel="AUROC difference (95% CI)")
save(fig, "fig2_contrasts")

fig, axs = plt.subplots(1, len(tags), figsize=(3.6 * len(tags) + 1, 2.9), squeeze=False)
for ax, t in zip(axs[0], tags):
    d = po[po.model == t]
    groups = [(d[d.policy.str.startswith("fixed")], GREY, "o", "Fixed depth"),
              (d[d.policy.str.startswith("gate tau")], AQUA, "s", "Risk gate"),
              (d[d.policy.str.startswith("gate + traj")], BLUE, "D", "Risk gate + trajectory")]
    for g, c, m, l in groups:
        g = g.sort_values("tokens")
        ax.plot(g.tokens, g.f1, color=c, lw=2, marker=m, ms=6, mec="white", mew=1, label=l)
    for _, r in groups[0][0].iterrows():
        ax.annotate(r.policy.replace("fixed ", ""), (r.tokens, r.f1), xytext=(0, -13), textcoords="offset points",
                    ha="center", fontsize=8, color=MUTED)
    r = d[d.policy.str.startswith("TASR")].iloc[0]
    ax.plot(r.tokens, r.f1, "*", color=ORANGE, ms=14, mec="white", label="TASR-style rule")
    ax.margins(y=0.2)
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.set(title=NAMES.get(t, t), xlabel="Input tokens per question, all calls", ylabel="Token F1")
h, l = axs[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout()
save(fig, "fig3_policies")
