#!/usr/bin/env python3
"""Report on the C11 exon-distance versions (dnm_cells.py outputs) -> notes/exd6_compare_q32.md and notes/exd6_compare_q32_*.tsv; adds the V1-family phat columns to work/export_q32.

  v1_export.py [ROOT [LABEL]]    (ROOT default work; work/test for the chr21 code-path test; work/q32_c11dn with label
                                    "V4 joint de novo" for the C11dn run)

V1 family: offsets log((O + K) / (Es + K)) per adjusted bin x class, from the de novos of the training fold under the C11 fit of
that fold (in-sample sums, t == fold), added to layer A of the other fold's C11 rate.
  V1     default: bins exonic, <= 200 bp; class sub6; all cohorts; K 20
  V1k0, V1k100   V1 with K 0 / 100
  V1c    V1 fitted on control-cohort de novos only (deCODE, GoNL, Conrad, Besenbacher, SSC siblings)
  V1f    bins exonic, 1-10, 11-50, 51-200, 201-500 (no N1 site is within 500 bp of an exon); class cls7 (sub6, CpG C>T apart); K 20
De novo O/E: Es = share of sum m in the fold x total de novos of that fold (as evaluate.py dnm_cells), folds pooled; 95% CI exact
Poisson on O. CAPS on ie == 2 SNVs with binomial SE sqrt(sum phat (1 - phat)) / n.
"""
import glob
import json
import os
import sys

import numpy as np
import polars as pl
from scipy.stats import chi2

from build_sites import BASE

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = sys.argv[1] if len(sys.argv) > 1 else "work"
V3L = " ".join(sys.argv[2:]) or "V3 no exd6"   # a multi-word label arrives as separate arguments
P = "notes/exd6_compare_q32" if ROOT == "work" else f"{ROOT}/exd6_compare_q32"
VN = {"0": "V0 C11", "1": "V1 de novo offsets", "1k0": "V1 K 0", "1k100": "V1 K 100", "1c": "V1 controls", "1f": "V1 fine",
      "2": "V2 carry inward", "3": V3L}
PH = {"0": "phat_c11", "1": "phat_c11dn", "1k0": "phat_c11dn_k0", "1k100": "phat_c11dn_k100", "1c": "phat_c11dn_ctrl",
      "1f": "phat_c11dn_fine", "2": "phat_c11in", "3": "phat_c11nx"}
if ROOT == "work":   # dnm_cells.py without MODEL has no third slot
    del VN["3"], PH["3"]
DB = ["intergenic", "exonic", "1-10", "11-50", "51-200", "201-500", "501-1000", "1001-5000", ">5000"]
SUB = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
CL7 = ["C>A", "C>G", "C>T non-CpG", "T>A", "T>C", "T>G", "CpG C>T"]
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
CTRL = {"Jonsson2017", "GONL", "Conrad2011", "Besenbacher2014"}
dbin, sub6 = pl.col("dbin"), pl.col("sub6")
cls7 = pl.when(pl.col("tcls") == 0).then(6).otherwise(sub6).cast(pl.Int8)
coarse = pl.when(dbin == 1).then(1).when(dbin.is_between(2, 4)).then(2).cast(pl.Int8)
fine = pl.when(dbin.is_between(1, 5)).then(dbin).cast(pl.Int8)
SPEC = {"1": ("O", coarse, sub6, 20), "1k0": ("O", coarse, sub6, 0), "1k100": ("O", coarse, sub6, 100),
        "1c": ("Oc", coarse, sub6, 20), "1f": ("O", fine, cls7, 20)}
chroms = sorted(int(p.split("chr")[-1][:-8]) for p in glob.glob(f"{ROOT}/q32/cells_chr*.parquet"))
print("chromosomes", chroms)
assert ROOT == "work/test" or chroms == list(range(1, 23)), chroms

dn = pl.concat([pl.read_parquet(f"{ROOT}/q32/dn_chr{c}.parquet").with_columns(pl.lit(c, pl.Int8).alias("chrom")) for c in chroms])
d = pl.read_parquet("data/tracks/dnm.parquet").filter(pl.col("chrom").is_in(chroms)).with_columns(
    pl.col("alt").replace_strict(CODE, default=None).cast(pl.Int8).alias("alt_g"),
    pl.col("sample").str.extract(r"\.([ps])\d$").alias("role"))
d = d.with_columns(pl.when(pl.col("study").is_in(list(CTRL)) | (pl.col("role") == "s")).then(pl.lit("control"))
                   .when(pl.col("role") == "p").then(pl.lit("SSC proband")).otherwise(pl.lit("other")).alias("group"))
j = d.join(dn.select("chrom", "pos", "alt_g", "dbin", "sub6", "tcls", "fold"), on=["chrom", "pos", "alt_g"])
Oc = j.filter(pl.col("group") == "control").group_by("fold", "dbin", "sub6", "tcls").len("Oc")

C = pl.concat([pl.read_parquet(f"{ROOT}/q32/cells_chr{c}.parquet") for c in chroms]).group_by("fold", "dbin", "sub6", "tcls", "t").agg(pl.all().sum())
C = C.join(Oc, on=["fold", "dbin", "sub6", "tcls"], how="left").with_columns(pl.col("Oc").fill_null(0))
tr = C.filter(pl.col("fold") == pl.col("t"))
ho = C.filter(pl.col("fold") != pl.col("t"))
offs = {}
for v, (oc, g, k, K) in SPEC.items():
    x = tr.with_columns((pl.col("E0") / pl.col("E0").sum().over("fold") * pl.col(oc).sum().over("fold")).alias("Es"), g.alias("g"),
                        k.alias("k")).filter(pl.col("g").is_not_null())
    x = x.group_by("t", "g", "k").agg(pl.col(oc).sum().alias("O"), pl.col("Es").sum()).sort("t", "g", "k")
    offs[v] = x.with_columns(((pl.col("O") + K) / (pl.col("Es") + K)).log().alias("off"))
    ho = (ho.with_columns(g.alias("g"), k.alias("k")).join(offs[v].select("t", "g", "k", "off"), on=["t", "g", "k"], how="left")
          .with_columns((pl.col("E0") * pl.col("off").fill_null(0).exp()).alias(f"E{v}")).drop("g", "k", "off"))
ho = ho.with_columns(cls7.alias("cls7"))
for v in VN:
    ho = ho.with_columns((pl.col(f"E{v}") / pl.col(f"E{v}").sum().over("fold") * pl.col("O").sum().over("fold")).alias(f"Es{v}"))


def ci(o, e):
    lo = np.where(o > 0, chi2.ppf(0.025, 2 * o) / 2, 0) / e
    return lo, chi2.ppf(0.975, 2 * o + 2) / 2 / e


def oe_table(g, by):
    t = g.group_by(by).agg(pl.col("O").sum(), *[pl.col(f"Es{v}").sum() for v in VN]).sort(by)
    o = t["O"].to_numpy().astype(float)
    cols = []
    for v in VN:
        e = t[f"Es{v}"].to_numpy()
        lo, hi = ci(o, e)
        cols += [pl.Series(f"oe{v}", o / e), pl.Series(f"lo{v}", lo), pl.Series(f"hi{v}", hi)]
    return t.with_columns(cols)


def rmsz(t, v):
    return float(np.sqrt(t.select(((pl.col("O") - pl.col(f"Es{v}")) ** 2 / pl.col(f"Es{v}")).mean()).item()))


L = ["", f"## Results ({len(chroms)} chromosomes)", "",
     "Versions: " + "; ".join(VN.values()) + ". Held out by chromosome parity throughout; V1-family offsets come from the training",
     "fold's de novos only. V1 is the requested version (exonic and <= 200 bp x 6 substitutions, all cohorts, shrinkage K 20); V1 K 0 /",
     "K 100 vary the shrinkage; V1 controls fits on control-cohort de novos only; V1 fine fits exonic, 1-10, 11-50, 51-200 and 201-500 bp",
     "separately (201-500 also has no N1 site) x 7 classes (CpG C>T apart).", ""]
if ROOT == "work":
    L += ["A further version, V4 = C11 refitted jointly with the training fold's de novos (fit_model --dn-data, weight 0.02, as C10noBdn",
          "in q30), runs separately; its tables are appended below as a section headed 'V4 joint de novo' when it finishes.", ""]
for v, lab, names in (("1", "exonic / <=200 bp", SUB), ("1c", "exonic / <=200 bp", SUB), ("1f", "", CL7)):
    L += [f"### Offsets {VN[v]} (log O/E under C11 in the training fold; de novos in brackets)", "",
          "| trained on fold | bin | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for (t, g), x in offs[v].group_by(["t", "g"], maintain_order=True):
        m = dict(zip(x["k"], zip(x["off"], x["O"])))
        L.append(f"| {t} | {DB[g] if v == '1f' else ('exonic' if g == 1 else '<=200 bp')} | "
                 + " | ".join(f"{m[i][0]:+.3f} ({m[i][1]:,})" if i in m else "" for i in range(len(names))) + " |")
    L.append("")

pooled = oe_table(ho, ["dbin"])
pooled.write_csv(f"{P}_oe_dbin.tsv", separator="\t")
L += ["### 1. De novo O/E by distance to the nearest exon, all cohorts, classes pooled (95% CI)", "",
      "| bin | de novos | " + " | ".join(VN.values()) + " |", "|---|---|" + "---|" * len(VN)]
for r in pooled.iter_rows(named=True):
    L.append(f"| {DB[r['dbin']]} | {r['O']:,} | " + " | ".join(f"{r[f'oe{v}']:.3f} ({r[f'lo{v}']:.3f}-{r[f'hi{v}']:.3f})" for v in VN) + " |")
gen = pooled.filter(dbin >= 1)
L += ["", "Steps in pooled O/E (51-200 minus 201-500; 201-500 minus 501-1000), rms z over the 8 genic bins, and rms z over the 56 genic",
      "bin x class cells (7 classes):", ""]
by7 = oe_table(ho, ["dbin", "cls7"])
by7.write_csv(f"{P}_oe_dbin_cls7.tsv", separator="\t")
for v in VN:
    x = dict(zip(pooled["dbin"], pooled[f"oe{v}"]))
    L.append(f"- {VN[v]}: {x[4] - x[5]:+.3f}; {x[5] - x[6]:+.3f}; rms z {rmsz(gen, v):.2f}; cells rms z {rmsz(by7.filter(dbin >= 1), v):.2f}")

for v in [v for v in ("0", "1", "1f", "2", "3") if v in VN]:
    L += ["", f"#### {VN[v]}: O/E by bin x class" + (" (de novos in brackets)" if v == "0" else ""), "",
          "| bin | " + " | ".join(CL7) + " |", "|---|" + "---|" * 7]
    for b in range(9):
        m = {r["cls7"]: r for r in by7.filter(dbin == b).iter_rows(named=True)}
        L.append(f"| {DB[b]} | " + " | ".join(
            f"{m[i][f'oe{v}']:.2f} ({m[i][f'lo{v}']:.2f}-{m[i][f'hi{v}']:.2f})" + (f" [{m[i]['O']:,}]" if v == "0" else "") if i in m else ""
            for i in range(7)) + " |")

L += ["", f"Track de novos matched to de novo rows by position and allele: {j.height:,} of {d.height:,} (dnm column total "
      f"{int(dn['dnm'].sum()):,})."]
share = ho.group_by("fold", "dbin").agg(*[pl.col(f"E{v}").sum() for v in VN])
share = share.with_columns(*[(pl.col(f"E{v}") / pl.col(f"E{v}").sum().over("fold")).alias(f"s{v}") for v in VN])
for grp in ("control", "SSC proband", "other"):
    g = j.filter(pl.col("group") == grp)
    O = g.group_by("fold", "dbin").len("O")
    T = g.group_by("fold").len("TO")
    e = share.join(T, on="fold").join(O, on=["fold", "dbin"], how="left").fill_null(0)
    e = e.with_columns(*[(pl.col(f"s{v}") * pl.col("TO")).alias(f"Es{v}") for v in VN])
    t = oe_table(e, ["dbin"])
    L += ["", f"### De novo O/E by bin, {grp} ({g.height:,} de novos; control = deCODE, GoNL, Conrad, Besenbacher, SSC siblings)", "",
          "| bin | de novos | " + " | ".join(VN.values()) + " |", "|---|---|" + "---|" * len(VN)]
    for r in t.iter_rows(named=True):
        L.append(f"| {DB[r['dbin']]} | {r['O']:,} | " + " | ".join(f"{r[f'oe{v}']:.3f} ({r[f'lo{v}']:.3f}-{r[f'hi{v}']:.3f})" for v in VN) + " |")

ll = pl.concat([pl.read_parquet(f"{ROOT}/q32/ll_chr{c}.parquet").with_columns(pl.lit(c % 2).alias("fold"), pl.lit(c).alias("chrom"))
                for c in chroms])
L += ["", "### 2. N1 held-out log-likelihood per site, difference from V0 (SE over 1-Mb blocks); the V1 family equals V0 on N1 (no N1",
      "row is exonic or <= 200 bp, checked per row; V1 fine also adjusts 201-500 bp, which N1 excludes by design)", "", "| fold | version | llobs | ll3 |", "|---|---|---|---|"]
for f, g in ll.group_by("fold", maintain_order=True):
    for v in [v for v in (2, 3) if str(v) in VN]:
        cells = []
        for k, n in (("llobs", "nobs"), ("ll3", "n3")):
            dd = (g[f"{k}_{v}"] - g[f"{k}_0"]).to_numpy()
            N = g[n].sum()
            u = (dd - g[n].to_numpy() * dd.sum() / N) / N
            cells.append(f"{dd.sum() / N:+.2e} +- {np.sqrt(len(u) / (len(u) - 1) * (u ** 2).sum()):.1e}")
        L.append(f"| {f[0]} | {VN[str(v)]} | " + " | ".join(cells) + " |")
    L.append(f"| {f[0]} | V0 per-site values | {g['llobs_0'].sum() / g['nobs'].sum():.6f} | {g['ll3_0'].sum() / g['n3'].sum():.6f} |")

th = {t: np.exp(np.clip(np.log(np.asarray(json.load(open(f"work/fit/C11_f{t}/params.json"))["theta"])), -12, 6)) for t in (0, 1)}


def phat(ea, eb, s):
    ea = np.clip(ea, -30, 15)
    l1p = np.log1p(np.exp(ea) * s)
    return np.exp(-np.logaddexp(0, -np.clip(eb, -20, 20)) + ea - (1 / s + 1) * l1p) / -np.expm1(-l1p / s)


cls, reg, dec = pl.col("cls"), pl.col("reg"), pl.col("dec")
canon = pl.col("worst_csq").is_in(["stop_gained", "splice_donor_variant", "splice_acceptor_variant"])
G = {"N1 control": pl.col("n1") == 1, "intronic": cls == 5, "intergenic non-N1": (cls == 0) & (pl.col("n1") == 0), "syn": cls == 1,
     "mis": cls == 2, "coding/splice (cls 3)": cls == 3, "canonical LoF": (cls == 3) & canon, "5' UTR": (reg & 1) > 0,
     "3' UTR": (reg & 2) > 0, "promoter (TSS +-1 kb)": (reg & 4) > 0, "splice region": (reg & 8) > 0,
     "syn LOEUF 1": (cls == 1) & (dec == 1), "syn LOEUF 10": (cls == 1) & (dec == 10),
     "mis LOEUF 1": (cls == 2) & (dec == 1), "mis LOEUF 10": (cls == 2) & (dec == 10)}
for b in range(2, 9):
    G[f"intronic, {DB[b]}"] = (cls == 5) & (dbin == b)
acc = []
for c in chroms:
    h = c % 2
    xp = f"{ROOT}/export_q32/chr{c}.parquet"
    x = pl.read_parquet(xp)
    q = pl.read_parquet(f"work/export_q31/chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "cls", "n1", "ie", "single"])
    a = pl.read_parquet(f"work/annot_q29/chr{c}.parquet")
    assert x.height == q.height == a.height and (x["pos"] == q["pos"]).all() and (a["pos"] == q["pos"]).all(), c
    ea, eb = x["ea"].to_numpy().astype(np.float64), x["eb"].to_numpy().astype(np.float64)
    s = th[1 - h][x["tcls"].to_numpy().astype(np.int64)]
    assert np.abs(phat(ea, eb, s) - x["phat_c11"].to_numpy()).max() < 1e-4, c
    new = {}
    for v, (_, g, k, _) in SPEC.items():
        o = x.select(g.alias("g"), k.alias("k")).with_columns(pl.lit(1 - h, pl.Int8).alias("t")).join(
            offs[v].select(pl.col("t").cast(pl.Int8), "g", "k", "off"), on=["t", "g", "k"], how="left", maintain_order="left")
        new[PH[v]] = phat(ea + o["off"].fill_null(0).to_numpy(), eb, s)
    x = x.drop([PH[v] for v in SPEC], strict=False).with_columns(*[pl.Series(n, p.astype(np.float32)) for n, p in new.items()])
    x.write_parquet(xp + ".tmp", compression="zstd")
    os.replace(xp + ".tmp", xp)
    e = q.hstack(a.select("reg", "dec")).with_columns(x["dbin"], *[x[PH[v]] for v in VN]).filter(pl.col("ie") == 2)
    b = (pl.scan_parquet(BASE).select("locus", "alleles", "AC", "filters", "worst_csq")
         .filter(pl.col("locus").str.starts_with(f"chr{c}:") & (pl.col("AC") > 0) & (pl.col("filters") == "PASS"))
         .with_columns(pl.col("locus").str.split(":").list.get(1).cast(pl.Int32).alias("pos"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 1).replace_strict(CODE, default=None).cast(pl.Int8).alias("ref_g"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 2).replace_strict(CODE, default=None).cast(pl.Int8).alias("alt_g"))
         .drop_nulls(["ref_g", "alt_g"]).select("pos", "ref_g", "alt_g", "worst_csq").unique(["pos", "ref_g", "alt_g"]).collect(engine="streaming"))
    lof = e.filter(cls == 3).select("pos", "ref_g", "alt_g").join(b, on=["pos", "ref_g", "alt_g"], how="left")
    e = e.join(lof.unique(["pos", "ref_g", "alt_g"]), on=["pos", "ref_g", "alt_g"], how="left")
    for g, f in G.items():
        acc.append(e.filter(f).select(pl.lit(g).alias("group"), pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
                                      *[pl.col(PH[v]).cast(pl.Float64).sum().alias(f"P{v}") for v in VN],
                                      *[(pl.col(PH[v]).cast(pl.Float64) * (1 - pl.col(PH[v]).cast(pl.Float64))).sum().alias(f"W{v}") for v in VN]))
    print("chr", c, e.height, "ie==2 rows; cls 3 without worst_csq", int(lof["worst_csq"].null_count()), flush=True)
k = pl.concat(acc).group_by("group", maintain_order=True).agg(pl.all().sum())
k = k.with_columns(*[((pl.col("O") - pl.col(f"P{v}")) / pl.col("n")).alias(f"caps{v}") for v in VN],
                   *[(pl.col(f"W{v}").sqrt() / pl.col("n")).alias(f"se{v}") for v in VN])
for name, (ga, gb) in {"mis - syn": ("mis", "syn"), "coding/splice - syn": ("coding/splice (cls 3)", "syn"),
                       "canonical LoF - syn": ("canonical LoF", "syn"), "syn LOEUF 1 - 10": ("syn LOEUF 1", "syn LOEUF 10"),
                       "mis LOEUF 1 - 10": ("mis LOEUF 1", "mis LOEUF 10")}.items():
    ra, rb = k.filter(pl.col("group") == ga), k.filter(pl.col("group") == gb)
    k = pl.concat([k, ra.select(pl.lit(name).alias("group"), pl.lit(None, pl.UInt32).alias("n"), pl.lit(None, pl.Int64).alias("O"),
                                *[pl.col(f"P{v}") for v in VN], *[pl.col(f"W{v}") for v in VN],
                                *[(ra[f"caps{v}"] - rb[f"caps{v}"]).alias(f"caps{v}") for v in VN],
                                *[(ra[f"se{v}"] ** 2 + rb[f"se{v}"] ** 2).sqrt().alias(f"se{v}") for v in VN])], how="vertical_relaxed")
k.drop([f"P{v}" for v in VN] + [f"W{v}" for v in VN]).write_csv(f"{P}_caps.tsv", separator="\t")
L += ["", "### 3. CAPS, filter-passing SNVs (ie == 2), held out; binomial SE (not block-clustered, so smaller than the SEs in",
      "q31_caps.md); change from V0 in brackets. Per-SNV V1 rates add the offset to layer A without the per-fold",
      "renormalisation used in the O/E tables, so the V1 CAPS include the small genome-wide rate shift.", "",
      "| group | n | " + " | ".join(VN.values()) + " | SE (V0) |", "|---|---|" + "---|" * (len(VN) + 1)]
for r in k.iter_rows(named=True):
    n = "" if r["n"] is None else f"{r['n']:,}"
    L.append(f"| {r['group']} | {n} | {r['caps0']:+.4f} | " + " | ".join(
        f"{r[f'caps{v}']:+.4f} ({r[f'caps{v}'] - r['caps0']:+.4f})" for v in VN if v != "0") + f" | {r['se0']:.4f} |")
L += ["", "### 4. Per-SNV export for intron-distance CAPS", "",
      f"{ROOT}/export_q32/chrN.parquet: same rows and order as work/export_q31/chrN.parquet (observed SNVs of the held-out fold; pos,",
      "alt_g, sub6, tcls, dbin as above), with " + ", ".join(f"{PH[v]} ({VN[v]})" for v in VN) + ". ie, cls and single are in",
      "export_q31 (hstack after a pos check)."]
md = f"{P}.md"
pre = open("notes/exd6_compare_q32.md").read().split("\n## Results")[0].rstrip("\n")
open(md, "w").write(pre + "\n" + "\n".join(L) + "\n")
print("\n".join(L))
