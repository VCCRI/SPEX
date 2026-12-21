"""Binned CAPS around MANE internal splice sites from splice_bins_v3.tsv: position bins x site reference score
set x SpliceAI removal (raw delta) x change group x model, filter-passing SNVs. "iMAPS-style, own exclusions" is iMAPS-style on the SNVs its
own rules keep (imaps_ok: Findlay filters, no A>G/T>C, no CpG island). Writes splice_bins_caps.tsv. Change groups: all; each
transcript-strand change; Lord et al. 2019 PolyPy contrast (PyPu = C>A, C>G, T>A, T>G vs other). Site 'both', bin 'canonical' = donor +1..+2
and acceptor -2..-1 pooled; 'exonic synonymous' = donor exon -3..-1 and acceptor exon +1..+3 pooled, MANE missense / stop / start-lost removed."""
import numpy as np
import pandas as pd

MODELS = ["SPEX", "iMAPS-style", "CAPS-2024-style", "MAPS-style", "C11"]
NT = "ACGT"
BINS = {
    "donor": [("exon -3..-1", -3, -1), ("+1..+2", 1, 2), ("+3..+6", 3, 6), ("+7..+20", 7, 20), ("+21..+50", 21, 50), ("+51..+200", 51, 200)],
    "acceptor": [("-200..-51", -200, -51), ("-50..-21", -50, -21), ("-20..-3", -20, -3), ("-2..-1", -2, -1), ("exon +1..+3", 1, 3),
                 ("PolyPy (Lord)", None, None)],
    "both": [("canonical", None, None), ("exonic synonymous", None, None), ("acceptor -20..-3 + donor +7..+20", None, None)],
}
POLYPY = [-3] + list(range(-17, -4))
SETS = {"S1 rs>=0.8": ["hi"], "S2 all": ["hi", "lo"], "S3 rs<0.8": ["lo"]}
REMOVAL = {"none": [-1, 0, 1, 2, 3], "raw <0.01": [0], "raw <0.05": [0, 1], "raw <0.2": [0, 1, 2]}

t = pd.read_csv("splice_bins_v3.tsv", sep="\t")
t["nonsyn"] = t["nonsyn"].astype(str).str.lower() == "true"
t = t[t["pass"].astype(str).str.lower() == "true"]
t["imaps_ok"] = t["imaps_ok"].astype(str).str.lower() == "true"
t["change"] = [f"{NT[r]}>{NT[a]}" for r, a in zip(t.ref_t, t.alt_t)]
t["pypu"] = np.where(t.ref_t.isin([1, 3]) & t.alt_t.isin([0, 2]), "PyPu", "other")


def caps(g, m):
    """n, O, CAPS and binomial SE of model m over the rows of g."""
    n, O, E, V = g[f"n_{m}"].sum(), g[f"O_{m}"].sum(), g[f"E_{m}"].sum(), g[f"V_{m}"].sum()
    o = O / n
    return n, O, (O - E) / n, np.sqrt(n * o * (1 - o) + V) / n


out = []
for site, bins in BINS.items():
    s = t[t.site == site]
    for name, lo, hi in bins:
        if name == "canonical":
            b = t[((t.site == "donor") & t.offset.between(1, 2)) | ((t.site == "acceptor") & t.offset.between(-2, -1))]
        elif name == "exonic synonymous":
            b = t[(((t.site == "donor") & t.offset.between(-3, -1)) | ((t.site == "acceptor") & t.offset.between(1, 3))) & ~t.nonsyn]
        elif name.startswith("acceptor -20"):
            b = t[((t.site == "acceptor") & t.offset.between(-20, -3)) | ((t.site == "donor") & t.offset.between(7, 20))]
        else:
            b = s[s.offset.isin(POLYPY)] if lo is None else s[s.offset.between(lo, hi)]
        for sn, rs in SETS.items():
            for rn, keep in REMOVAL.items():
                x = b[b.rs.isin(rs) & b.sai.isin(keep)]
                groups = [("all", x)] + [(c, g) for c, g in x.groupby("change")] + [(f"Lord {k}", g) for k, g in x.groupby("pypu")]
                for gname, g in groups:
                    for m in MODELS:
                        if g[f"n_{m}"].sum():
                            out.append((site, name, sn, rn, gname, m, *caps(g, m)))
                    gi = g[g.imaps_ok]
                    if gi["n_iMAPS-style"].sum():
                        out.append((site, name, sn, rn, gname, "iMAPS-style, own exclusions", *caps(gi, "iMAPS-style")))
r = pd.DataFrame(out, columns=["site", "bin", "set", "removal", "change", "model", "n", "O", "caps", "se"])
r.to_csv("splice_bins_caps.tsv", sep="\t", index=False, float_format="%.5g")
v = r[(r.set == "S1 rs>=0.8") & (r.change == "all") & r.removal.isin(["none", "raw <0.01"])].pivot_table(
    index=["site", "bin", "removal"], columns="model", values="caps", sort=False)
print(v.round(4).to_string())
