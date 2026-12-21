"""Our MAPS-style CAPS per Lord et al. 2019 position against their published ExAC and DDD MAPS (sources/lord2019/MAPS_FS10_combined_to_CI.txt),
from splice_bins_v3.tsv: all MANE internal sites (no reference score filter), no SpliceAI removal, SNVs whose MANE consequence is missense,
stop gained, stop lost or start lost dropped as Lord did. Rows: all observed SNVs and filter-passing. Also the PolyPy pyrimidine-to-purine
vs other contrast under every model. Writes lord_compare.tsv."""
import numpy as np
import pandas as pd

L = pd.read_csv("../sources/lord2019/MAPS_FS10_combined_to_CI.txt", sep="\t")
t = pd.read_csv("splice_bins_v3.tsv", sep="\t")
t = t[~t.nonsyn.astype(str).str.lower().eq("true")]
MODELS = ["MAPS-style", "SPEX", "CAPS-2024-style", "iMAPS-style", "C11"]


def ours(q):
    """Lord position label -> (site, our offset)."""
    k = int(q[3:]) if q[3:] else 0
    return ("donor", k if k > 0 else k - 1) if q.startswith("don") else ("acceptor", k if k < 0 else k + 1)


def caps(g, m):
    """CAPS and binomial SE of model m over the rows of g."""
    n, O, E, V = g[f"n_{m}"].sum(), g[f"O_{m}"].sum(), g[f"E_{m}"].sum(), g[f"V_{m}"].sum()
    o = O / n
    return (O - E) / n, np.sqrt(n * o * (1 - o) + V) / n


rows = []
for rl, d in [("all", t), ("pass", t[t["pass"].astype(str).str.lower() == "true"])]:
    for q in L.CQ.unique():
        if q[:3] not in ("don", "acc") or "_" in q:
            continue
        s, o = ours(q)
        g = d[(d.site == s) & (d.offset == o)]
        if len(g):
            rows.append((rl, q, g.n.sum(), *caps(g, "MAPS-style")))
    pp = d[(d.site == "acceptor") & d.offset.isin([-3] + list(range(-17, -4)))]
    py = pp.ref_t.isin([1, 3]) & pp.alt_t.isin([0, 2])
    for m in MODELS:
        (c1, s1), (c2, s2) = caps(pp[py], m), caps(pp[~py], m)
        rows.append((rl, f"PolyPy PyPu-Other {m}", len(pp), c1 - c2, np.hypot(s1, s2)))
r = pd.DataFrame(rows, columns=["rows", "CQ", "n", "ours", "se"])
for st in ["ExAC", "DDD"]:
    r = r.merge(L[L.Set == st][["CQ", "ps_adjusted", "standard_error"]].rename(columns={"ps_adjusted": st, "standard_error": f"{st}_se"}),
                on="CQ", how="left")
r["z_ExAC"] = (r.ours - r.ExAC) / np.hypot(r.se, r.ExAC_se)
r.to_csv("lord_compare.tsv", sep="\t", index=False, float_format="%.5g")
p = r[~r.CQ.str.startswith("PolyPy")]
for rl, g in p.groupby("rows"):
    print(rl, "positions", len(g), "corr", round(g.ours.corr(g.ExAC), 3), "median |z|", round(g.z_ExAC.abs().median(), 2),
          "mean diff", round((g.ours - g.ExAC).mean(), 4), "|z|>3:", list(g[g.z_ExAC.abs() > 3].CQ))
print(r[r.CQ.str.startswith("PolyPy") | r.CQ.isin(["don", "don-1", "don-5", "acc", "acc+1", "don+5", "acc-3"])].round(4).to_string(index=False))
