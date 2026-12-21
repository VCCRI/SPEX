#!/usr/bin/env python3
"""De novo O/E by exon distance and by region with V1ss beside C11, V1 fine and V4, all cohorts, held out.
Joins work/q41/cells (dnm_cells_spex.py) to work/q34/cells on fold x dbin x reg10 x sub6 x tcls (n and O asserted equal; layout of dnm_cells_comparison.py).
-> work/q41/oe_dbin.tsv, work/q41/oe_reg10.tsv (dnm_cells_comparison.py columns plus S_v1ss), notes/q41_dnm_distance.md,
   exonic columns of figures_paper/fig4_three_models.tsv (C11 = v0, V1 = v1f, V1ss, V4 = v4).
"""
import os

import numpy as np
import polars as pl
from scipy.stats import chi2

VN = {"v0": "V0 C11", "v1f": "V1 fine", "v1ss": "V1ss", "v4": "V4 joint de novo"}
DB = ["intergenic", "exonic", "1-10", "11-50", "51-200", "201-500", "501-1000", "1001-5000", ">5000"]
RG = ["intergenic", "CDS", "5' UTR", "3' UTR", "lncRNA exon", "other exon", "promoter", "intronic <= 200", "intronic 201-1000",
      "intronic 1001-5000", "intronic > 5000"]
K = ["fold", "dbin", "reg10", "sub6", "tcls"]
os.chdir(os.path.dirname(os.path.abspath(__file__)))

a = pl.concat([pl.read_parquet(f"work/q34/cells_chr{c}.parquet") for c in range(1, 23)]).group_by(K).agg(pl.all().sum())
b = pl.concat([pl.read_parquet(f"work/q41/cells_chr{c}.parquet") for c in range(1, 23)]).group_by(K).agg(pl.all().sum())
C = a.join(b, on=K, how="full", coalesce=True)
assert C.height == a.height == b.height and (C["n"] == C["n_right"]).all() and (C["O"] == C["O_right"]).all()
C = C.with_columns(*[(pl.col(f"E_{v}") / pl.col(f"E_{v}").sum().over("fold") * pl.col("O").sum().over("fold")).alias(f"S_{v}") for v in VN])


def oe(by, labels):
    t = C.group_by(by).agg(pl.col("O").sum(), *[pl.col(f"S_{v}").sum() for v in VN]).sort(by)
    o = t["O"].to_numpy().astype(float)
    out = ["| " + by + " | de novos | " + " | ".join(VN.values()) + " |", "|---|---|" + "---|" * len(VN)]
    for i in range(t.height):
        cells = []
        for v in VN:
            e = t[f"S_{v}"][i]
            lo = chi2.ppf(0.025, 2 * o[i]) / 2 / e if o[i] > 0 else 0
            cells.append(f"{o[i] / e:.3f} ({lo:.3f}-{chi2.ppf(0.975, 2 * o[i] + 2) / 2 / e:.3f})")
        out.append(f"| {labels[t[by][i]]} | {int(o[i]):,} | " + " | ".join(cells) + " |")
    t.write_csv(f"work/q41/oe_{by}.tsv", separator="\t")
    return t, out


L = ["# q41 de novo O/E with V1ss (held out, all cohorts; dnm_distance_report.py)", "",
     "Es = share of sum m in the fold x the fold's de novos, folds pooled, exact Poisson 95% CI; V0 / V1 fine / V4 from work/q34 cells,",
     "V1ss from work/q41 cells on the same rows.", "",
     "## By distance to the nearest exon (Supp Fig S5 layout)", ""]
tb, lines = oe("dbin", DB)
L += lines + ["", "Steps (51-200 minus 201-500; 201-500 minus 501-1000), rms z over the 8 genic bins and the 56 genic bin x class cells:", ""]
cl = pl.when(pl.col("tcls") == 0).then(6).otherwise(pl.col("sub6"))
cc = C.filter(pl.col("dbin") > 0).group_by(pl.col("dbin"), cl.alias("cls7")).agg(pl.col("O").sum(), *[pl.col(f"S_{v}").sum() for v in VN])
g = tb.filter(pl.col("dbin") > 0)
for v in VN:
    r = (tb["O"] / tb[f"S_{v}"]).to_numpy()
    z = np.sqrt(((g["O"] - g[f"S_{v}"]) ** 2 / g[f"S_{v}"]).mean())
    zc = np.sqrt(((cc["O"] - cc[f"S_{v}"]) ** 2 / cc[f"S_{v}"]).mean())
    L.append(f"- {VN[v]}: {r[4] - r[5]:+.3f}; {r[5] - r[6]:+.3f}; rms z {z:.2f}; cells rms z {zc:.2f}")
_, lines = oe("reg10", RG)
L += ["", "## By region (reg10)", ""] + lines
open("notes/q41_dnm_distance.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

ex = tb.filter(pl.col("dbin") == 1)
o = ex["O"].item()
f = pl.read_csv("figures_paper/fig4_three_models.tsv", separator="\t").drop("exonic_dnm_O_all_cohorts", "exonic_dnm_oe_all_cohorts",
                                                                          "exonic_dnm_se_all_cohorts", strict=False)
mv = {"C11": "v0", "V1": "v1f", "V1ss": "v1ss", "V4": "v4"}
r = [o / ex[f"S_{mv[m]}"].item() for m in f["model"]]
f = f.with_columns(pl.lit(o).alias("exonic_dnm_O_all_cohorts"), pl.Series("exonic_dnm_oe_all_cohorts", r),
                   pl.Series("exonic_dnm_se_all_cohorts", [x / np.sqrt(o) for x in r]))
f.write_csv("figures_paper/fig4_three_models.tsv", separator="\t")
print(f.select("model", "exonic_dnm_O_all_cohorts", "exonic_dnm_oe_all_cohorts"))
