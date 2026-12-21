"""Fig. 2: SPEX calibrates the SNVs that iMAPS excludes. (a) Share of gnomAD v4.1 autosomal SNVs removed by the iMAPS
exclusions, by region (imaps_exclusion_shares.tsv). (b) De novo template / coding rate ratio by change class in single-gene
deep introns (denovo-db non-SSC genomes; fig_excluded_dnm_strand.tsv from ie_phatstrand.py). (c) Template minus coding
CAPS of held-out neutral SNVs by change class, (d) CAPS of neutral CpG transitions by CpG island and methylation (strand_models.tsv,
filter-passing SNVs).
Four models; 95% binomial CIs. Writes fig_excluded.{png,pdf}."""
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

fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.6), gridspec_kw={"hspace": 0.62, "wspace": 0.25})
ax = axes[0, 0]
REG = ["all", "pro-\nmoters", "5' UTR", "CDS", "3' UTR", "introns", "intergenic"]
AG = [28.7, 24.4, 19.6, 20.6, 28.2, 29.1, 28.6]
EITHER = [30.1, 33.8, 51.8, 34.2, 29.7, 30.1, 29.7]
x = np.arange(len(REG))
ax.bar(x, AG, 0.65, color="#7f7f7f", label="A>G/T>C changes", zorder=3)
ax.bar(x, np.subtract(EITHER, AG), 0.65, bottom=AG, color="#c9c9c9", label="other changes in CpG islands", zorder=3)
for xi, e in zip(x, EITHER):
    ax.text(xi, e + 1, f"{e:.0f}%", ha="center", va="bottom", fontsize=6)
ax.set_xticks(x)
ax.set_xticklabels(["all", "pro-\nmoters", "5' UTR", "CDS", "3' UTR", "introns", "inter-\ngenic"])
ax.set_ylim(0, 60)
ax.set_ylabel("SNVs excluded by iMAPS (%)")
ax.legend(frameon=False, fontsize=6.3, handletextpad=0.3, loc="upper right")

ax = axes[0, 1]
for i, c in enumerate(CLS):
    r = dn.loc[c]
    ax.errorbar(i, r.rate_ratio_template_over_coding, yerr=[[r.rate_ratio_template_over_coding - r.lo], [r.hi - r.rate_ratio_template_over_coding]],
                fmt="o", color="#444444", ms=4, elinewidth=0.8, capsize=0)
ax.axhline(1, color="#9c9c9c", lw=0.6)
ax.set_ylabel("De novo rate ratio,\ntemplate / coding strand")

ax = axes[1, 0]
for j, (m, label, col, mk) in enumerate(MODELS):
    off = (j - 1.5) * 0.17
    for i, c in enumerate(CLS):
        t, k = s.loc[(f"{c}, template strand", m)], s.loc[(f"{c}, coding strand", m)]
        ax.errorbar(i + off, t.caps - k.caps, yerr=1.96 * np.hypot(t.se, k.se), fmt=mk, color=col, ms=4, mec="white", mew=0.5,
                    elinewidth=0.8, capsize=0, label=label if i == 0 else None, zorder=3)
ax.axhline(0, color="#9c9c9c", lw=0.6, zorder=1)
ax.set_ylabel("CAPS, template − coding")
ax.legend(frameon=False, fontsize=6.3, handletextpad=0.3, loc="best")

ax = axes[1, 1]
GR = [("CpG island", "0"), ("CpG island", "1-5"), ("CpG island", "6+"), ("outside islands", "0"), ("outside islands", "1-5"),
      ("outside islands", "6+")]
for j, (m, label, col, mk) in enumerate(MODELS):
    off = (j - 1.5) * 0.17
    for i, (cg, lv) in enumerate(GR):
        r = s.loc[(f"{cg}, methylation {lv}", m)]
        ax.errorbar(i + off, r.caps, yerr=1.96 * r.se, fmt=mk, color=col, ms=4, mec="white", mew=0.5, elinewidth=0.8, capsize=0, zorder=3)
ax.axhline(0, color="#9c9c9c", lw=0.6, zorder=1)
ax.set_xticks(range(len(GR)))
ax.set_xticklabels([lv for cg, lv in GR])
ax.set_xlabel("methylation level:  CpG island (left), outside islands (right)")
ax.axvline(2.5, color="#cccccc", lw=0.6)
ax.set_ylabel("CAPS, neutral CpG transitions")


x6 = pd.read_csv("fig_caps_models_final_x.tsv", sep="\t")
x6 = x6[x6.rows == "pass"].set_index(["group", "model"])
ax = axes[2, 0]
G6 = ["synonymous", "5' UTR", "3' UTR", "non-coding RNA exon", "deep intronic (N1)", "intergenic (N1)"]
SER = [("V1", "SPEX, all SNVs", "#f47230", "white"), ("V1, iMAPS exclusions", "SPEX, SNVs iMAPS keeps", "#f47230", None),
       ("iMAPS-style, own exclusions", "iMAPS-style, SNVs iMAPS keeps", "#257de0", None)]
for j, (m, label, col, mfc) in enumerate(SER):
    off = (j - 1) * 0.22
    for i, g in enumerate(G6):
        r = x6.loc[(g, m)]
        ax.errorbar(i + off, r.caps, yerr=1.96 * r.se, fmt="o", color=col, mfc=mfc or col, mec=col if mfc else "white", ms=4, mew=0.8,
                    elinewidth=0.8, capsize=0, label=label if i == 0 else None, zorder=3)
ax.axhline(0, color="#9c9c9c", lw=0.6, zorder=1)
ax.set_xticks(range(len(G6)))
ax.set_xticklabels(["synony-\nmous", "5' UTR", "3' UTR", "ncRNA\nexon", "deep\nintronic", "inter-\ngenic"])
ax.set_ylabel("CAPS")
ax.legend(frameon=False, fontsize=6.3, handletextpad=0.3, loc="upper right")

ax = axes[2, 1]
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
                   plt.Line2D([], [], marker="o", ls="", color="#555555", ms=4, label="filter-passing SNVs")],
          frameon=False, fontsize=6.3, handletextpad=0.3, loc="lower left")

for ax in (axes[0, 1], axes[1, 0]):
    ax.set_xticks(range(len(CLS)))
    ax.set_xticklabels([LAB.get(c, c) for c in CLS])
for ax, l in zip(axes.ravel(), "abcdef"):
    ax.set_title(l, loc="left", fontweight="bold", fontsize=9)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
fig.savefig("fig_excluded.png", dpi=300, bbox_inches="tight")
fig.savefig("fig_excluded.pdf", bbox_inches="tight")
