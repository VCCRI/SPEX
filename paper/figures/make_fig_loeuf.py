"""Supplementary figure: CAPS of filter-passing synonymous and missense SNVs by gene LOEUF decile under SPEX and the three
refitted baselines (caps_loeuf.tsv). Writes fig_loeuf.{png,pdf} and prints the decile 1 - 10 gradient per model."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "Helvetica", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})
MODELS = [("MAPS-style", "MAPS-style", "#8c8c8c"), ("CAPS-2024-style", "CAPS-2024-style", "#00b894"),
          ("iMAPS-style, own exclusions", "iMAPS-style (own exclusions)", "#257de0"), ("V1", "SPEX", "#f47230")]
t = pd.read_csv("caps_loeuf_x.tsv", sep="\t")
t = t[t.rows == "pass"]

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.3})
for ax, g, title in zip(axes, ["synonymous", "missense"], "ab"):
    for j, (m, label, col) in enumerate(MODELS):
        s = t[(t.group == g) & (t.model == m)].sort_values("dec")
        x = s.dec + (j - 1.5) * 0.15
        ax.errorbar(x, s.caps, yerr=1.96 * s.se_block, fmt="o-", color=col, ms=3, lw=0.7, elinewidth=0.7, label=label)
        d1, d10 = s.set_index("dec").loc[1], s.set_index("dec").loc[10]
        print(f"{g:10s} {label:16s} decile 1 {d1.caps:+.4f}  decile 10 {d10.caps:+.4f}  gradient {d1.caps - d10.caps:.4f} "
              f"(SE {np.hypot(d1.se_block, d10.se_block):.4f})")
    ax.axhline(0, color="#9c9c9c", lw=0.6)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("LOEUF decile (1 = most constrained)")
    ax.set_ylabel(f"CAPS, {g} SNVs")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=9)
axes[0].legend(frameon=False, fontsize=6.3)
fig.savefig("fig_loeuf.png", dpi=300, bbox_inches="tight")
fig.savefig("fig_loeuf.pdf", bbox_inches="tight")
