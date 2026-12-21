"""Supplementary figure: our MAPS-style CAPS per Lord et al. 2019 splice position (lord_compare.tsv: all MANE internal sites,
filter-passing SNVs, no SpliceAI removal, missense dropped as in their filter) against their ExAC MAPS, 95% CIs; dashed line y = x."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
c = pd.read_csv("lord_compare.tsv", sep="\t")
c = c[(c.rows == "pass") & ~c.CQ.str.startswith("PolyPy")]
fig, ax = plt.subplots(figsize=(3.0, 3.0))
ax.errorbar(c.ExAC, c.ours, xerr=1.96 * c.ExAC_se, yerr=1.96 * c.se, fmt="o", color="#8c8c8c", ms=2.2, elinewidth=0.4)
lim = [-0.03, 0.17]
ax.plot(lim, lim, color="#9c9c9c", lw=0.6, ls="--")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("MAPS, Lord et al. (ExAC)")
ax.set_ylabel("MAPS-style CAPS (gnomAD v4.1)")
fig.savefig("fig_lord_positions.png", dpi=300, bbox_inches="tight")
fig.savefig("fig_lord_positions.pdf", bbox_inches="tight")
