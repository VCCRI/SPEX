#!/usr/bin/env python3
"""Interval sets for the iMAPS-style pipeline. Writes data/intervals.npz with per-chromosome merged intervals:
dnase (UCSC wgEncodeRegDnaseClustered, any overlap = 1; Findlay used DNase > 0), h3k9 (Roadmap E062 H3K9me3 broadPeak, lifted hg19 -> hg38;
Findlay's text does not say whether they lifted it), island (UCSC cpgIslandExtUnmasked), lcr (gnomAD LCRFromHengHg38), gapc (UCSC gap + centromeres),
ig25 (intergenic: >= 25 kb from any GENCODE v32 gene entry, minus gap/centromere, long stretches trimmed to 1.5 x 75th percentile length,
centred; Findlay ~330 Mb)."""
import gzip, sys, numpy as np, pandas as pd
sys.path.insert(0, "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact"); from ie_common import *  # noqa
iv = {}
iv["dnase"] = load_bed(f"{DATA}/wgEncodeRegDnaseClustered.txt.gz", 1, 2, 3)
iv["island"] = load_bed(f"{DATA}/cpgIslandExtUnmasked.txt.gz", 1, 2, 3)
iv["h3k9"] = load_bed(f"{DATA}/E062-H3K9me3.hg38.bed")
iv["lcr"] = load_bed(f"{DATA}/LCRFromHengHg38.txt")
g1 = load_bed(f"{DATA}/gap.txt.gz", 1, 2, 3); g2 = load_bed(f"{DATA}/centromeres.txt.gz", 1, 2, 3)
iv["gapc"] = {c: merge(np.concatenate([g1.get(c, (np.array([], np.int64),) * 2)[0], g2.get(c, (np.array([], np.int64),) * 2)[0]]),
                       np.concatenate([g1.get(c, (np.array([], np.int64),) * 2)[1], g2.get(c, (np.array([], np.int64),) * 2)[1]])) for c in AUTOS}
genes = []
with gzip.open(f"{DATA}/gencode.v32.annotation.gtf.gz", "rt") as f:
    for l in f:
        if l.startswith("#"): continue
        p = l.split("\t", 5)
        if p[2] == "gene": genes.append((p[0][3:] if p[0].startswith("chr") else p[0], int(p[3]) - 1, int(p[4])))
genes = pd.DataFrame(genes, columns=["chrom", "start", "end"]); idx = fai(FA)
raw = {}
for c in AUTOS:
    g = genes[genes.chrom == c]; st, en = merge(np.maximum(g.start.to_numpy() - 25000, 0), g.end.to_numpy() + 25000)
    L = idx["chr" + c][0]; cs = np.concatenate([[0], en]); ce = np.concatenate([st, [L]]); k = ce > cs; cs, ce = cs[k], ce[k]
    gs, ge = iv["gapc"][c]                                     # subtract gaps/centromeres
    pieces = []
    for s, e in zip(cs, ce):
        cur = s
        j = np.searchsorted(ge, s, side="right")
        while j < len(gs) and gs[j] < e:
            if gs[j] > cur: pieces.append((cur, gs[j]))
            cur = max(cur, ge[j]); j += 1
        if cur < e: pieces.append((cur, e))
    raw[c] = np.array(pieces, np.int64).reshape(-1, 2)
lens = np.concatenate([r[:, 1] - r[:, 0] for r in raw.values()]); cap = 1.5 * np.percentile(lens, 75)
tot = 0
for c, r in raw.items():
    ln = r[:, 1] - r[:, 0]; cut = np.maximum(ln - cap, 0) / 2
    st = (r[:, 0] + np.floor(cut)).astype(np.int64); en = (r[:, 1] - np.ceil(cut)).astype(np.int64)
    iv.setdefault("ig25", {})[c] = (st, en); tot += (en - st).sum()
print(f"ig25: {len(lens)} stretches, 75th pct {np.percentile(lens, 75):,.0f} bp, cap {cap:,.0f} bp, total {tot / 1e6:.1f} Mb (Findlay ~330 Mb)")
for k, v in iv.items(): print(k, sum((e - s).sum() for s, e in v.values()) / 1e6, "Mb")
np.savez_compressed(f"{DATA}/intervals.npz", **{f"{k}|{c}|{w}": v[c][i] for k, v in iv.items() for c in v for i, w in enumerate(("s", "e"))})
