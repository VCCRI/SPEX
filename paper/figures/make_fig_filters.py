"""Supplementary Fig. S2: CAPS of synonymous and neutral SNVs with and without filter-failing SNVs, four models
(fig_caps_models_final.tsv). Writes fig_filters.{png,pdf}."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "Helvetica", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
MODELS = [("MAPS-style", "MAPS-style", "#8c8c8c", "o"), ("CAPS-2024-style", "CAPS-2024-style", "#00b894", "o"),
          ("iMAPS-style", "iMAPS-style", "#257de0", "o"), ("V1", "SPEX", "#f47230", "o")]
CLS = ["C>A", "C>G", "C>T non-CpG", "A>T", "A>G", "A>C", "CpG C>T"]
LAB = {"C>T non-CpG": "C>T\nnon-CpG", "CpG C>T": "CpG\nC>T"}
dn = pd.read_csv("fig_excluded_dnm_strand.tsv", sep="\t")
dn = dn[dn.region == "DI"].set_index("change").rename(index={"C>T CpG": "CpG C>T"})
s = pd.read_csv("strand_models.tsv", sep="\t")
s = s[s.rows == "pass"].set_index(["group", "model"])
f = pd.read_csv("fig_caps_models_final.tsv", sep="\t").set_index(["group", "rows", "model"])

fig, ax = plt.subplots(figsize=(3.5, 2.5))
G = ["synonymous", "deep intronic (N1)", "intergenic (N1)"]
for j, (m, label, col, mk) in enumerate(MODELS):
    off = (j - 1.5) * 0.17
    for i, g in enumerate(G):
        a, p = f.loc[(g, "all", m)], f.loc[(g, "pass", m)]
        ax.plot([i + off] * 2, [a.caps, p.caps], color=col, lw=0.7, zorder=2)
        ax.errorbar(i + off, a.caps, yerr=1.96 * a.se, fmt=mk, mfc="white", mec=col, color=col, ms=4, mew=0.8, elinewidth=0.8, capsize=0, zorder=3)
        ax.errorbar(i + off, p.caps, yerr=1.96 * p.se, fmt=mk, color=col, ms=4, mec="white", mew=0.5, elinewidth=0.8, capsize=0, zorder=4)
ax.axhline(0, color="#9c9c9c", lw=0.6, zorder=1)
ax.set_xticks(range(len(G)))
ax.set_xticklabels(["synonymous", "deep intronic\n(neutral set)", "intergenic\n(neutral set)"])
ax.set_ylabel("CAPS")
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=4, label="all SNVs"),
                   plt.Line2D([], [], marker="o", ls="", color="#555555", ms=4, label="filter-passing SNVs")] + [plt.Line2D([], [], marker="o", ls="", color=col, ms=4, label=label) for m, label, col, mk in MODELS],
          frameon=False, fontsize=6.3, handletextpad=0.3, loc="best")
ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
fig.savefig("fig_filters.png", dpi=300, bbox_inches="tight")
fig.savefig("fig_filters.pdf", bbox_inches="tight")
