"""Fig. 3 (exonic rate sensitivity; was Fig. 4) with plain model-group labels. Adapted from mutability_design
figures_paper/make_fig4_final.py V1; inputs copied to fig4_data/ on 2026-12-15. Run from figures/. Models C11 (neutral only), V4 (C11 refitted jointly with de novos) and V1ss (SPEX, V1 plus the strand term at same-strand gene overlaps; labelled V1 below) from
mutability_design figures_paper/fig4_three_models.tsv: filter-passing CAPS, CDS de novo O/E with all studies pooled."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CM = 1 / 2.54
ORANGE, PURPLE = "#f47230", "#8e5bb5"
INK2, GRID = "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 6, "pdf.fonttype": 42,
                     "errorbar.capsize": 0})

t = pd.read_csv("fig4_three_models.tsv", sep="\t").query("model != 'V1'").replace({"model": {"V1ss": "V1"}})
m = pd.DataFrame({"model": t.model, "cds_oe": t.cds_dnm_oe_all, "cds_oe_se": t.cds_dnm_se_all,
                  "syn": t.syn_caps_pass, "syn_se": t.syn_se_pass, "mis_syn": t.mis_minus_syn_pass, "mis_syn_se": t.mis_minus_syn_se_pass,
                  "lof_syn": t.lof_minus_syn_pass, "lof_syn_se": t.lof_minus_syn_se_pass})
assert sorted(m.model) == ["C11", "V1", "V4"]
m["kind"] = np.where(m.model == "V1", "spex", np.where(m.model == "V4", "joint", "neutral"))
STYLE = {"neutral": (ORANGE, "SPEX, neutral fit only"), "joint": (PURPLE, "joint fit with de novo SNVs"), "spex": (ORANGE, "SPEX")}
FACE = {"neutral": "white", "joint": PURPLE, "spex": ORANGE}

fig, axs = plt.subplots(1, 2, figsize=(17.8 * CM, 6.2 * CM), gridspec_kw=dict(wspace=0.32))
ax = axs[0]
b1, b0 = np.polyfit(m.cds_oe, m.syn, 1)
xs = np.linspace(min((m.cds_oe - 1.96 * m.cds_oe_se).min(), 1) - 0.01, max((m.cds_oe + 1.96 * m.cds_oe_se).max(), 1) + 0.01, 50)
ax.plot(xs, b0 + b1 * xs, color=INK2, lw=0.7, ls="--", zorder=0)
for kind, (col, lab) in STYLE.items():
    s = m[m.kind == kind]
    ax.errorbar(s.cds_oe, s.syn, xerr=1.96 * s.cds_oe_se, yerr=1.96 * s.syn_se, fmt="o", color=col, mfc=FACE[kind],
                ms=4.2 if kind == "spex" else 3.6, mec=col, mew=0.8, elinewidth=0.6, zorder=3 if kind == "spex" else 2, label=lab)
ax.set_ylim(-0.004, m.syn.max() + 0.003)
ax.set_xlim(xs[0], xs[-1])
ax.axvline(1, color=GRID, lw=0.8, zorder=0)
ax.axhline(0, color=INK2, lw=0.6, zorder=0)
ax.set_xlabel("CDS de novo O/E (all studies, held out)")
ax.set_ylabel("Synonymous CAPS")
ax.set_title("a", loc="left", fontweight="bold", fontsize=9)

ax = axs[1]
for key, mk, lab in (("mis_syn", "o", "missense - synonymous"), ("lof_syn", "s", "stop-gained and canonical splice - synonymous")):
    for kind, (col, _) in STYLE.items():
        s = m[m.kind == kind]
        ax.errorbar(s.cds_oe, s[key], yerr=1.96 * s[f"{key}_se"], fmt=mk, color=col, mfc=FACE[kind], ms=4.2 if kind == "spex" else 3.6,
                    mec=col, mew=0.8, elinewidth=0.6, zorder=3 if kind == "spex" else 2)
    ax.plot([], [], mk, color=INK2, ms=3.2, label=lab)
ax.set_xlabel("CDS de novo O/E (all studies, held out)")
ax.set_ylabel("CAPS contrast")
ax.set_ylim(0, None)
ax.legend(loc="lower left")
ax.set_title("b", loc="left", fontweight="bold", fontsize=9)

h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, handletextpad=0.2)
fig.savefig("fig4_exon_rate.png", dpi=300, bbox_inches="tight")
fig.savefig("fig4_exon_rate.pdf", bbox_inches="tight")
print(f"slope {b1:+.3f}; syn {m.syn.min():+.4f} to {m.syn.max():+.4f}; mis-syn {m.mis_syn.min():.4f} to {m.mis_syn.max():.4f}; "
      f"lof-syn {m.lof_syn.min():.4f} to {m.lof_syn.max():.4f}")
