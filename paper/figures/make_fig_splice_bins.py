"""Splice-region figure from splice_bins_caps.tsv (splice_bins_tables.py on splice_bins_v2.tsv). MANE internal sites with SpliceAI reference
score >= 0.8, filter-passing SNVs, 95% CIs. a: canonical and extended motif bins, all SNVs. b: intronic bins beyond the motifs, SNVs with raw
SpliceAI delta < 0.01; iMAPS-style shown on the SNVs its own exclusions keep. c: T>C minus A>G CAPS (transcript strand) in the same bins and
SNVs as b (no iMAPS-style, which excludes A>G/T>C). "SPEX, neutral fit only" = C11 (SPEX without de novo offsets).
d: Lord et al. 2019 polypyrimidine-tract contrast (pyrimidine-to-purine minus other, acceptor -17..-5 and -3), all MANE internal sites, all
SNVs, with their published ExAC and DDD values. The per-position comparison with Lord et al. is made by make_fig_lord_positions.py."""
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
SPEX = [("C11", "#f47230", "o_open"), ("SPEX", "#f47230", "o")]
LABEL = {"C11": "SPEX, neutral fit only"}
BASE = [("MAPS-style", "#8c8c8c", "o"), ("CAPS-2024-style", "#00b894", "o")]
IMAPS = [("iMAPS-style, own exclusions", "#257de0", "o")]
MOTIF = [("both", "exonic synonymous", "Synonymous,\n≤3 bp from intron"), ("both", "canonical", "Canonical\ndinucleotides"),
         ("donor", "+3..+6", "Donor +3 to +6"), ("both", "acceptor -20..-3 + donor +7..+20", "Acceptor −20 to −3,\ndonor +7 to +20")]
INTRON = [("span", "exon", "Synonymous"), ("span", "21-50", "21 to 50"), ("span", "51-200", "51 to 200"), ("span", "201-500", "201 to 500"),
          ("span", "501-1000", "501 to 1,000"), ("span", "1001-5000", "1,001 to 5,000"), ("span", ">5000", ">5,000")]
RM = "raw <0.01"

r = pd.concat([pd.read_csv(f, sep="\t") for f in ("splice_bins_caps.tsv", "splice_span_v2_caps.tsv")])
r = r[r.set == "S1 rs>=0.8"].set_index(["site", "bin", "removal", "change", "model"])


def val(site, b, rem, ch, m):
    """CAPS and SE for one cell; T>C - A>G difference when ch is 'gap'."""
    if ch == "gap":
        (c1, s1), (c2, s2) = val(site, b, rem, "T>C", m), val(site, b, rem, "A>G", m)
        return c1 - c2, np.hypot(s1, s2)
    x = r.loc[(site, b, rem, ch, m)]
    return x.caps, x.se


def panel(ax, bins, rem, ch, models, labels=True):
    """Horizontal points with 95% CIs for each model across bins, first bin at the top."""
    y = -np.arange(len(bins))
    w = 0.8 / len(models)
    for j, (m, col, mk) in enumerate(models):
        cs = np.array([val(s, b, rem, ch, m) for s, b, _ in bins])
        ax.errorbar(cs[:, 0], y - (j - (len(models) - 1) / 2) * w, xerr=1.96 * cs[:, 1], fmt="o", color=col, ms=2.8, elinewidth=0.75,
                    mfc="white" if mk == "o_open" else col, mew=0.8, label=LABEL.get(m, m))
    ax.set_yticks(y, [lab for _, _, lab in bins] if labels else [])
    for k in y[1::2]:
        ax.axhspan(k - 0.5, k + 0.5, color="#f2f2f2", zorder=0, lw=0)
    ax.set_ylim(y[-1] - 0.5, 0.5)
    ax.axvline(0, color="#9c9c9c", lw=0.6)


fig = plt.figure(figsize=(7.0, 6.6))
outer = fig.add_gridspec(2, 1, hspace=0.4)
top = outer[0].subgridspec(1, 2, wspace=0.5)
bot = outer[1].subgridspec(1, 2, wspace=0.5)
ga = top[0].subgridspec(1, 2, width_ratios=[3, 1.3], wspace=0.08)
axes = [fig.add_subplot(ga[0]), fig.add_subplot(top[1]), fig.add_subplot(bot[0])]
a2 = fig.add_subplot(ga[1], sharey=axes[0])
panel(axes[0], MOTIF, "none", "all", BASE + SPEX)
panel(a2, MOTIF, "none", "all", BASE + SPEX)
axes[0].set_yticks(-np.arange(len(MOTIF)), [lab for _, _, lab in MOTIF])
axes[0].set_xlim(-0.005, 0.055)
a2.set_xlim(0.125, 0.16)
a2.set_xticks([0.14])
a2.spines["left"].set_visible(False)
a2.tick_params(left=False, labelleft=False)
for x0, ax in ((1, axes[0]), (0, a2)):
    ax.plot([x0, x0], [0, 0], transform=ax.transAxes, marker=[(-1, -1.5), (1, 1.5)], ms=6, mew=0.6, color="black", clip_on=False, ls="none")
axes[0].set_xlabel("CAPS")
axes[0].xaxis.set_label_coords(0.67, -0.1)
panel(axes[1], INTRON, RM, "all", BASE + IMAPS + SPEX)
axes[1].set_xlabel("CAPS")
axes[1].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
for ax in axes[1:3]:
    ax.axhline(-0.5, color="#555555", lw=0.6, ls=":")
panel(axes[2], INTRON, RM, "gap", BASE + SPEX)
axes[2].set_xlabel("CAPS, T>C − A>G")
for ax in axes[1:3]:
    ax.set_xlim(-0.005, 0.037)

L = pd.read_csv("../sources/lord2019/MAPS_FS10_combined_to_CI.txt", sep="\t").set_index(["Set", "CQ"])
q = pd.read_csv("splice_bins_caps.tsv", sep="\t")
q = q[(q.set == "S2 all") & (q.bin == "PolyPy (Lord)")].set_index(["removal", "change", "model"])
ax = fig.add_subplot(bot[1])
DM = [("MAPS-style", "#8c8c8c", "o"), ("CAPS-2024-style", "#00b894", "o"), ("iMAPS-style, own exclusions", "#257de0", "o"),
      ("C11", "#f47230", "o_open"), ("SPEX", "#f47230", "o")]
for k, st in enumerate(["DDD", "ExAC"]):
    d = L.loc[(st, "PyPu"), "ps_adjusted"] - L.loc[(st, "Other"), "ps_adjusted"]
    se = np.hypot(L.loc[(st, "PyPu"), "standard_error"], L.loc[(st, "Other"), "standard_error"])
    ax.errorbar(d, -k * 0.4, xerr=1.96 * se, fmt="o", color="#8c8c8c", ms=2.8, elinewidth=0.75)
for j, (m, col, mk) in enumerate(DM):
    c1, s1 = q.loc[("none", "Lord PyPu", m), ["caps", "se"]]
    c2, s2 = q.loc[("none", "Lord other", m), ["caps", "se"]]
    ax.errorbar(c1 - c2, -0.9 - j * 0.16, xerr=1.96 * np.hypot(s1, s2), fmt="o", color=col, ms=2.8, elinewidth=0.75,
                mfc="white" if mk == "o_open" else col, mew=0.8)
ax.set_yticks([0, -0.4, -1.22], ["Lord et al. 2019,\nDDD", "Lord et al. 2019,\nExAC", "This study,\ngnomAD v4.1"])
ax.set_ylim(-1.75, 0.3)
ax.axhline(-0.65, color="#555555", lw=0.6, ls=":")
ax.axvline(0, color="#9c9c9c", lw=0.6)
ax.set_xlabel("CAPS, Py>Pu − other")
axes.append(ax)

for ax, l in zip(axes, "abcde"):
    ax.set_title(l, loc="left", fontweight="bold", fontsize=9)
h, lab = axes[1].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.97))
fig.savefig("fig_splice_bins.png", dpi=300, bbox_inches="tight")
fig.savefig("fig_splice_bins.pdf", bbox_inches="tight")
