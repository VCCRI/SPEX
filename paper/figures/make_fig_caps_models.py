"""Fig. 3: CAPS by variant class under four expected-singleton models: (a) coding and (b) non-coding classes, filter-passing SNVs; 95% binomial CIs (reads fig_caps_models_final.tsv from caps_models_final.py; argument: model column, V1 by default)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
import pandas as pd

plt.rcParams.update({"font.family": "Helvetica", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
FINAL = sys.argv[1] if len(sys.argv) > 1 else "V1"
d = pd.read_csv("fig_caps_models_final_x.tsv", sep="\t")
T = {r: d[d["rows"] == r].set_index(["group", "model"]) for r in ("all", "pass")}
MODELS = [("MAPS-style", "MAPS-style", "#8c8c8c", "o"), ("CAPS-2024-style", "CAPS-2024-style", "#00b894", "o"),
          ("iMAPS-style, own exclusions", "iMAPS-style (own exclusions)", "#257de0", "o"), (FINAL, "SPEX", "#f47230", "o")]
COD = ["synonymous", "missense", "essential splice", "stop gained"]
NC = ["synonymous", "5' UTR", "3' UTR", "non-coding RNA exon", "deep intronic (N1)", "intergenic (N1)"]
LAB = {"essential splice": "essential\nsplice", "non-coding RNA exon": "non-coding\nRNA exon",
       "other non-coding exon": "exon of\nother\ntranscripts\nonly", "deep intronic (N1)": "deep\nintronic\n(neutral set)",
       "intergenic (N1)": "intergenic\n(neutral set)"}
fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.9), gridspec_kw={"width_ratios": [4, 5.4], "wspace": 0.25})
for ax, groups, title in ((axes[0], COD, "a"), (axes[1], NC[1:], "b")):
    for j, (m, label, col, mk) in enumerate(MODELS):
        off = (j - 1.5) * 0.17
        for i, g in enumerate(groups):
            p = T["pass"].loc[(g, m)]
            ax.errorbar(i + off, p["caps"], yerr=1.96 * p["se"], fmt=mk, color=col, ms=4.5, mec="white", mew=0.5,
                        elinewidth=0.8, capsize=0, label=label if i == 0 else None, zorder=3)
    ax.axhline(0, color="#9c9c9c", lw=0.6, zorder=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([LAB.get(g, g) for g in groups], fontsize=6.5 if len(groups) < 6 else 6)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=9)
    ax.set_ylabel("CAPS")
    ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
axes[0].legend(frameon=False, loc="upper left", fontsize=6.5, handletextpad=0.3)
fig.savefig("fig_caps_models.png", dpi=300, bbox_inches="tight")
fig.savefig("fig_caps_models.pdf", bbox_inches="tight")
