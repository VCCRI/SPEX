"""CAPS for the synonymous and exon-distance bins of splice_span_v2.tsv, in the layout of splice_bins_caps.tsv: site 'span',
set 'S1 rs>=0.8' (flanking sites all reference score >= 0.8), pass rows. Writes splice_span_v2_caps.tsv."""
import numpy as np
import pandas as pd

M = ["SPEX", "C11", "iMAPS-style", "CAPS-2024-style", "MAPS-style"]
t = pd.read_csv("splice_span_v2.tsv", sep="\t")
t = t[t["pass"] & t.hi]
CH = {"all": None, "T>C": (3, 1), "A>G": (0, 2)}
out = []
for rem, f in [("none", t.sai >= -1), ("raw <0.01", t.sai == 0)]:
    for ch, ra in CH.items():
        s = t[f] if ra is None else t[f & (t.ref_t == ra[0]) & (t.alt_t == ra[1])]
        for b, g in s.groupby("bin"):
            for m, gm, col in [(m, g, m) for m in M] + [("iMAPS-style, own exclusions", g[g.imaps_ok], "iMAPS-style")]:
                n, O, E, V = (gm[f"{k}_{col}"].sum() for k in ("n", "O", "E", "V"))
                o = O / n
                out.append(("span", b, "S1 rs>=0.8", rem, ch, m, n, O, (O - E) / n, np.sqrt(n * o * (1 - o) + V) / n))
pd.DataFrame(out, columns=["site", "bin", "set", "removal", "change", "model", "n", "O", "caps", "se"]).to_csv(
    "splice_span_v2_caps.tsv", sep="\t", index=False, float_format="%.5g")
