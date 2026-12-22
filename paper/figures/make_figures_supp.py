#!/usr/bin/env python3
"""Supplementary figures for the CAPS calibration paper.
Reads summary TSVs only (no per-SNV files). Writes fig_*.png (300 dpi) and fig_*.pdf into this directory.
  python make_figures_supp.py   (fig_access, fig_backoff and fig_models need inputs not shipped here)"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

H = os.environ.get("IMAPS_RUN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "imaps_run"))
OUT = os.path.dirname(os.path.abspath(__file__))
CM = 1 / 2.54
W1, W2 = 8.5 * CM, 17.8 * CM
# dataviz reference palette, light mode (validated adjacent and first-3 all-pairs); low-contrast slots carry
# a secondary encoding (marker shape or legend + direct labels)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SEQ = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]          # ordinal blue ramp, steps 250 / 400 / 550 / 700
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": ["Nimbus Sans", "Helvetica", "Arial"], "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "lines.linewidth": 1.0,
    "errorbar.capsize": 0, "axes.titlelocation": "left", "axes.titleweight": "bold"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def tag(ax, s):
    ax.set_title(s, loc="left", fontweight="bold", fontsize=8)


def zero(ax, axis="x", v=0.0):
    (ax.axvline if axis == "x" else ax.axhline)(v, color=INK2, lw=0.6, zorder=0)


# ---------------------------------------------------------------- (a) methylation source
def fig_methsrc():
    C = pd.read_csv(f"{H}/methsrc/methsrc_compare.tsv", sep="\t")
    C = C[C.scope == "non-island"].set_index("model")
    rows = [("bed (16)", "Germline map, 16 levels", BLUE), ("bed3", "Germline map, 3 levels", BLUE),
            ("enc (10)", "Testis WGBS, deciles", ORANGE), ("enc3", "Testis WGBS, 3 levels", ORANGE)]
    P = pd.read_csv(f"{H}/methsrc/methsrc_cells.tsv", sep="\t")
    P = P[(P.bed >= 0) & (P.enc >= 0) & (P.sites > 0) & (P.isl == 0)]   # non-island CpGs scored by both sources, as the deviance test

    def rates(col):
        g = P.groupby(col)[["sites", "dnm"]].sum()
        r = 1e4 * g.dnm / g.sites; se = 1 / np.sqrt(g.dnm.clip(lower=1))
        return g, r, r * np.exp(-1.96 * se), r * np.exp(1.96 * se)

    fig, axs = plt.subplots(1, 4, figsize=(W2, 5.2 * CM), gridspec_kw=dict(width_ratios=[1, 1, 1.25, 1.0], wspace=0.6))
    for ax, col, ttl, lab in ((axs[0], "dnm_dev_explained", "a", "De novo CpG transitions"),
                              (axs[1], "gnomad_dev_explained", "b", "gnomAD singletons")):
        y = np.arange(len(rows))[::-1]
        for yi, (k, l, c) in zip(y, rows):
            v = C.loc[k, col]
            hatch = None if k in ("bed (16)", "enc (10)") else "//////"
            ax.barh(yi, v, height=0.62, color=c if hatch is None else "white", edgecolor=c, hatch=hatch, lw=0.8)
            ax.text(v + 0.02, yi, f"{v:.2f}", va="center", ha="left", fontsize=6.5, color=INK)
        ax.set_yticks(y); ax.set_yticklabels([l for _, l, _ in rows] if ax is axs[0] else [])
        ax.set_xlim(0, 1.12); ax.set_xticks([0, 0.5, 1]); ax.set_xlabel("Share of between-cell deviance")
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{ttl}  {lab}", loc="left", fontweight="bold", fontsize=7.5)
    g, r, lo, hi = rates("bed")
    ax = axs[2]; x = g.index.to_numpy()
    ax.errorbar(x, r, yerr=[r - lo, hi - r], fmt="o", ms=3, color=BLUE, elinewidth=0.8, mec="white", mew=0.4)
    ax.set_xlabel("Germline map level (0-15)"); ax.set_ylabel("De novo rate per $10^4$ CpG sites")
    ax.set_xticks([0, 5, 10, 15]); ax.set_title("c  De novo rate, germline map", loc="left", fontweight="bold", fontsize=7.5)
    g2, r2, lo2, hi2 = rates("enc")
    ax2 = axs[3]; x2 = g2.index.to_numpy()
    ax2.errorbar(x2, r2, yerr=[r2 - lo2, hi2 - r2], fmt="s", ms=3, color=ORANGE, elinewidth=0.8, mec="white", mew=0.4)
    ax2.set_xticks(range(10)); ax2.set_xticklabels([str(i + 1) for i in range(10)])
    ax2.set_xlabel("WGBS methylation decile"); ax2.set_title("d  De novo rate, testis WGBS", loc="left", fontweight="bold", fontsize=7.5)
    lim = (0, max(hi.max(), hi2.max()) * 1.05)
    for a in (ax, ax2):
        a.set_ylim(lim); a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True)
    ax2.set_yticklabels([])
    save(fig, "fig_methsrc")
    # numbers for the README / consistency check
    def lmh(col, cuts):
        x = P.assign(l=np.select(cuts, ["L", "M"], "H")).groupby("l")[["sites", "dnm"]].sum()
        return (1e4 * x.dnm / x.sites).round(2).to_dict()
    return dict(bed3=lmh("bed", [P.bed == 0, P.bed <= 5]), enc3=lmh("enc", [P.enc <= 1, P.enc <= 5]),
                bed_dnm=int(P.dnm.sum()))


# ---------------------------------------------------------------- (b) de novo rate vs exon distance
def fig_dnm_distance():
    S = pd.read_csv(f"{H}/nearexon_1d/check1d_dnm_cpg_strata_by_study.tsv", sep="\t")
    S = S[(S.gtype == "pc") & (S.meth == "H") & (S.island.astype(str) == "False")]
    bins = ["intron 51-200", "intron 201-1000", "intron 1001-5000"]
    blab = ["51-200", "201-1,000", "1,001-5,000"]
    T = pd.read_csv(f"{H}/txdist/t1_dnm.tsv", sep="\t")
    T = T[T.cls == "CpG ti H"]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 5.6 * CM), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.3))
    ax = axs[0]; x = np.arange(len(bins))
    out = {}
    for i, (src, lab, c, m) in enumerate((("Jonsson2017", "deCODE", BLUE, "o"), ("Yuen2017", "MSSNG", ORANGE, "s"))):
        s = S[S.src == src].set_index("bin").loc[bins]
        xo = x + (i - 0.5) * 0.22
        ax.errorbar(xo, s.ratio, yerr=[s.ratio - s.lo, s.hi - s.ratio], fmt=m, ms=3.5, color=c, elinewidth=0.9, mec="white",
                    mew=0.4, label=f"{lab} (n = {int(s.dnm.sum() + s.ref_dnm.iloc[0]):,} DNMs)")
        out[lab] = s[["ratio", "lo", "hi"]].round(3).values.tolist()
    zero(ax, "y", 1.0)
    ax.set_xticks(x); ax.set_xticklabels(blab); ax.set_xlim(-0.5, len(bins) - 0.5)
    ax.set_xlabel("Distance to nearest exon (bp), protein-coding introns")
    ax.set_ylabel("De novo rate ratio vs introns > 5,000 bp")
    ax.set_ylim(0.6, 1.2); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="lower left", handletextpad=0.3, borderaxespad=0.2)
    ax.set_title("a", loc="left", fontweight="bold", fontsize=8)
    # B: by testis expression, pooled non-SSC cohorts; ratio vs > 5,000 bp within the same expression level, strands combined
    ax = axs[1]
    tl = ["<1", "1-10", "10-50", ">=50"]; tlab = ["< 1 TPM", "1-10 TPM", "10-50 TPM", "≥ 50 TPM"]
    db = ["51-1000", "1001-5000", ">5000"]; dlab = ["51-1,000", "1,001-5,000", "> 5,000\n(reference)"]
    G = T[T.dbin.isin(db)].groupby(["tpm", "dbin"])[["dnm", "sites"]].sum()
    resB = {}
    for j, (t, lab) in enumerate(zip(tl, tlab)):
        g = G.loc[t].reindex(db); ref = g.loc[">5000"]
        rr = (g.dnm / g.sites) / (ref.dnm / ref.sites)
        se = np.sqrt(1 / g.dnm + 1 / ref.dnm); se[">5000"] = 0
        lo, hi = rr * np.exp(-1.96 * se), rr * np.exp(1.96 * se)
        xo = np.arange(len(db)) + (j - 1.5) * 0.15
        ax.errorbar(xo, rr, yerr=[rr - lo, hi - rr], fmt="o-", ms=3.2, color=SEQ[j], elinewidth=0.9, lw=0.9, mec="white", mew=0.4,
                    label=f"{lab} ({int(g.dnm.sum()):,})")
        resB[lab] = [round(v, 3) for v in rr[:2]] + [[round(a, 3), round(b, 3)] for a, b in zip(lo[:2], hi[:2])]
    zero(ax, "y", 1.0)
    ax.set_xticks(range(len(db))); ax.set_xticklabels(dlab); ax.set_xlim(-0.5, len(db) - 0.5)
    ax.set_xlabel("Distance to nearest exon (bp), protein-coding introns")
    ax.set_ylabel("Rate ratio vs > 5,000 bp, same expression")
    ax.set_ylim(0.6, 1.3); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(title="Testis expression (DNMs)", loc="upper left", handletextpad=0.3, borderaxespad=0.2, title_fontsize=6.5, ncol=2,
              columnspacing=0.8)
    ax.set_title("b", loc="left", fontweight="bold", fontsize=8)
    save(fig, "fig_dnm_distance")
    return dict(by_study=out, by_tpm=resB)


# ---------------------------------------------------------------- (c) accessibility strata
def fig_access():
    A = pd.read_csv(f"{H}/backoff_l/t2_neutral_strata.tsv", sep="\t")
    A = A[(A.scheme == "access") & (A.n >= 20000) & A.model.isin(["base", "dhcg", "dhcga"])].copy()
    A[["region", "dnase", "k9", "chg"]] = A.stratum.str.split("|", expand=True)
    states = [(r, d, k) for r in ("intergenic", "deep intronic") for d in ("True", "False") for k in ("False", "True")]
    def slab(r, d, k):
        acc = {("True", "False"): "DNase", ("True", "True"): "DNase + H3K9me3", ("False", "True"): "H3K9me3",
               ("False", "False"): "neither"}[(d, k)]
        return f"{'Intergenic' if r == 'intergenic' else 'Deep intronic'}, {acc}"
    models = [("base", "t3x4+dist (base)", BLUE, "o"), ("dhcg", "+ DNase x H3K9me3, CpG only", ORANGE, "s"),
              ("dhcga", "+ accessibility offset, non-CpG", AQUA, "D")]
    chgs = [("CpG ti", "CpG transitions"), ("A>G pair", "A>G pair"), ("other", "Other non-CpG")]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 7.0 * CM), sharey=True, gridspec_kw=dict(wspace=0.12, width_ratios=[1.35, 1, 1]))
    y = np.arange(len(states))[::-1]
    for ax, (cg, cl), pl in zip(axs, chgs, "ABC"):
        for i, (m, ml, c, mk) in enumerate(models):
            s = A[(A.model == m) & (A.chg == cg)].set_index(["region", "dnase", "k9"]).reindex(states)
            yo = y + (1 - i) * 0.24
            ax.errorbar(s.caps * 1e3, yo, xerr=[(s.caps - s.lo) * 1e3, (s.hi - s.caps) * 1e3], fmt=mk, ms=3, color=c,
                        elinewidth=0.9, mec="white", mew=0.35, label=ml)
        zero(ax, "x")
        for yy in y[:-1]:
            ax.axhline(yy - 0.5, color=GRID, lw=0.4, zorder=0)
        ax.axhline(3.5, color=INK2, lw=0.5, zorder=0)
        ax.set_xlabel("Held-out mean residual (x $10^{-3}$)")
        ax.set_title(f"{pl}  {cl}", loc="left", fontweight="bold", fontsize=7.5)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(y); axs[0].set_yticklabels([slab(*s) for s in states]); axs[0].set_ylim(-0.6, len(states) - 0.4)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.13), handletextpad=0.3, columnspacing=1.5)
    save(fig, "fig_access")
    return A


# ---------------------------------------------------------------- (d) standard vs exclusive back-off
def fig_backoff():
    X = pd.read_csv(f"{H}/backoff_x/t2_neutral_strata.tsv", sep="\t")
    X = X[(X.scheme == "cells") & (X.n >= 20000)].copy(); X["chg"] = X.stratum.str.split("|").str[-1]
    M = X.groupby(["model", "chg"]).apply(lambda g: np.average(g.caps, weights=g.n), include_groups=False).unstack()
    L = pd.read_csv(f"{H}/backoff_x/b_loglik.tsv", sep="\t").set_index("model").vs_base_x1e4
    pairs = [("sig", "sigx", "Significance\nrule (iMAPS)"), ("k7", "k7x", "7-mer\nlevel"), ("base", "basex", "Base\n(t3x4+dist)")]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 5.0 * CM), gridspec_kw=dict(wspace=0.5, width_ratios=[1, 1, 1.25]))
    x = np.arange(len(pairs)); w = 0.34
    for ax, cg, ttl in ((axs[0], "A>G pair", "A  A>G pair"), (axs[1], "other", "B  Other non-CpG")):
        for k, (lab, c, h) in enumerate((("Standard back-off", ORANGE, None), ("Exclusive back-off", BLUE, None))):
            v = [M.loc[p[k], cg] * 1e4 for p in pairs]
            ax.bar(x + (k - 0.5) * w, v, width=w - 0.04, color=c, label=lab)
        zero(ax, "y")
        ax.set_xticks(x); ax.set_xticklabels([p[2] for p in pairs]); ax.tick_params(axis="x", length=0)
        ax.set_ylabel("Held-out mean residual (x $10^{-4}$)"); ax.set_ylim(-1, 8)
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_title(ttl, loc="left", fontweight="bold", fontsize=7.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.17), handlelength=1.0, handletextpad=0.4, columnspacing=1.5)
    ax = axs[2]
    for k, c in enumerate((ORANGE, BLUE)):
        v = [L[p[k]] for p in pairs]
        ax.bar(x + (k - 0.5) * w, v, width=w - 0.04, color=c)
        for xi, vi in zip(x + (k - 0.5) * w, v):
            if abs(vi) > 1e-9:
                ax.text(xi, vi + (0.03 if vi > 0 else -0.03), f"{vi:+.2f}", ha="center", va="bottom" if vi > 0 else "top", fontsize=5.5)
    zero(ax, "y")
    ax.set_xticks(x); ax.set_xticklabels([p[2] for p in pairs]); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Held-out log-likelihood vs base\n(x $10^{-4}$ nats per SNV)"); ax.set_ylim(-0.45, 0.75)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_title("C  Log-likelihood", loc="left", fontweight="bold", fontsize=7.5)
    save(fig, "fig_backoff")
    return M, L


# ---------------------------------------------------------------- (e) combined model comparison
def fig_models():
    S = pd.read_csv(f"{H}/backoff_c/t2_neutral_summary.tsv", sep="\t")
    Lc = pd.read_csv(f"{H}/backoff_c/b_loglik.tsv", sep="\t").set_index("model")
    Lx = pd.read_csv(f"{H}/backoff_x/b_loglik.tsv", sep="\t").set_index("model")
    assert abs(Lc.loc["base", "ll"] - Lx.loc["base", "ll"]) < 1e-3 and Lc.loc["base", "n"] == Lx.loc["base", "n"]
    LL = Lc if "k7x" in Lc.index else pd.concat([Lc, Lx.loc[["k7x"]]])
    models = [("base", "t3x4+dist (base)", BLUE, "o"), ("k7x", "k7x", ORANGE, "s"), ("k7dhax", "k7dhax", AQUA, "D"),
              ("k7dhax+acc", "k7dhax+acc (recommended)", YELLOW, "^")]
    schemes = [("cells", "Model cells"), ("ctx3", "3-mer context"), ("dist", "Exon distance"), ("meth", "Methylation"),
               ("gc", "GC decile"), ("access", "Accessibility")]
    # table
    rows = []
    for sc, sl in schemes:
        for what in ("rms", "max_abs"):
            r = {"measure": f"held-out {'RMS' if what == 'rms' else 'worst stratum |residual|'}: {sl}",
                 "strata": int(S[S.scheme == sc].strata.iloc[0])}
            for m, ml, _, _ in models:
                r[m] = S[(S.scheme == sc) & (S.model == m)][what].iloc[0]
            rows.append(r)
    r = {"measure": "held-out log-likelihood vs base (x1e-4 nats per SNV; 341,117,439 SNVs)", "strata": ""}
    for m, ml, _, _ in models:
        r[m] = round(LL.loc[m, "vs_base_x1e4"], 3)
    rows.append(r)
    Tb = pd.DataFrame(rows)
    Tb.to_csv(f"{OUT}/fig_models_table.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 5.6 * CM), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.55))
    ax = axs[0]; y = np.arange(len(schemes))[::-1]
    for i, (m, ml, c, mk) in enumerate(models):
        v = [S[(S.scheme == sc) & (S.model == m)].rms.iloc[0] * 1e3 for sc, _ in schemes]
        ax.plot(v, y + (1.5 - i) * 0.17, mk, ms=3.6, color=c, mec="white", mew=0.35, ls="none", label=ml)
    ax.set_xscale("log"); ax.set_xlim(0.15, 4); ax.set_xticks([0.2, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_yticks(y); ax.set_yticklabels([sl for _, sl in schemes]); ax.tick_params(axis="y", length=0)
    for yy in y[:-1]:
        ax.axhline(yy - 0.5, color=GRID, lw=0.4, zorder=0)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_ylim(-0.6, len(schemes) - 0.4)
    ax.set_xlabel("Held-out RMS residual (x $10^{-3}$, log scale)")
    ax.set_title("A  Calibration by strata scheme", loc="left", fontweight="bold", fontsize=7.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handletextpad=0.3, columnspacing=1.2)
    ax = axs[1]; x = np.arange(len(models))
    for i, (m, ml, c, mk) in enumerate(models):
        v = LL.loc[m, "vs_base_x1e4"]
        ax.bar(i, v, width=0.62, color=c)
        ax.text(i, v + 0.02, f"{v:+.2f}" if m != "base" else "0 (ref.)", ha="center", va="bottom", fontsize=6)
    zero(ax, "y")
    ax.set_xticks(x); ax.set_xticklabels(["base", "k7x", "k7dhax", "k7dhax\n+acc"]); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Held-out log-likelihood vs base\n(x $10^{-4}$ nats per SNV)"); ax.set_ylim(0, 0.9)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title("B  Per-SNV prediction", loc="left", fontweight="bold", fontsize=7.5)
    save(fig, "fig_models")
    return Tb


if __name__ == "__main__":
    print(fig_methsrc())
    print(fig_dnm_distance())
