#!/usr/bin/env python3
"""Region flags and gene LOEUF decile for the rows of work/export/chr{N}.parquet, from GENCODE v49 MANE Select transcripts.

  annotate_genes.py CHROM

reg bits: 1 5' UTR, 2 3' UTR (MANE 'UTR' features, 5' / 3' by position relative to the CDS and strand), 4 promoter
(MANE TSS +-1 kb), 8 splice region (VEP splice_region: exonic 1-3 bp or intronic 3-8 bp from an internal exon boundary;
canonical intronic 1-2 excluded).
dec: gnomAD v4.1 LOEUF decile (lof.oe_ci.upper_bin_decile + 1, 1 = most constrained) of the MANE transcript whose CDS covers
the position; 0 = none. Output work/annot_q29/chr{N}.parquet (pos, reg, dec), row-aligned with the export.
"""
import gzip
import os
import re
import sys

import numpy as np
import polars as pl

D = os.path.dirname(os.path.abspath(__file__))
CONSTRAINT = "/g/data/jb96/steve/CAPS_extensions_2026/residual/data/gnomad.v4.1.constraint_metrics.tsv"
c = f"chr{int(sys.argv[1])}"

con = pl.read_csv(CONSTRAINT, separator="\t", null_values="NA", infer_schema_length=0).filter(
    pl.col("transcript").str.starts_with("ENST") & (pl.col("mane_select") == "true") & pl.col("lof.oe_ci.upper_bin_decile").is_not_null())
dec_of = dict(zip(con["transcript"], con["lof.oe_ci.upper_bin_decile"].cast(pl.Int8) + 1))

tx = {}
with gzip.open(f"{D}/data/dl/gencode.v49.annotation.gtf.gz", "rt") as fh:
    for line in fh:
        if not line.startswith(c + "\t") or "MANE_Select" not in line:
            continue
        f = line.split("\t")
        if f[2] not in ("transcript", "exon", "CDS", "UTR"):
            continue
        t = re.search(r'transcript_id "([^".]+)', f[8]).group(1)
        r = tx.setdefault(t, {"strand": f[6], "exon": [], "CDS": [], "UTR": []})
        if f[2] == "transcript":
            r["span"] = (int(f[3]), int(f[4]))
        else:
            r[f[2]].append((int(f[3]), int(f[4])))

e = pl.read_parquet(f"{D}/work/export/{c}.parquet", columns=["pos"])
L = int(e["pos"].max()) + 2000
reg = np.zeros(L + 1, np.int8)
dec = np.zeros(L + 1, np.int8)
for t, r in tx.items():
    plus = r["strand"] == "+"
    tss = r["span"][0] if plus else r["span"][1]
    reg[max(tss - 1000, 1):tss + 1001] |= 4
    if r["CDS"]:
        lo, hi = min(a for a, _ in r["CDS"]), max(b for _, b in r["CDS"])
        for a, b in r["CDS"]:
            dec[a:b + 1] = np.maximum(dec[a:b + 1], dec_of.get(t, 0))
        for a, b in r["UTR"]:
            five = (b < lo) if plus else (a > hi)
            reg[a:b + 1] |= 1 if five else 2
    ex = sorted(r["exon"])
    for (_, e1), (s2, _) in zip(ex[:-1], ex[1:]):
        for a, b in ((e1 - 2, e1), (e1 + 3, e1 + 8), (s2 - 8, s2 - 3), (s2, s2 + 2)):   # VEP splice_region: exon 1-3, intron 3-8
            reg[a:b + 1] |= 8

p = e["pos"].to_numpy()
os.makedirs(f"{D}/work/annot_q29", exist_ok=True)
pl.DataFrame({"pos": e["pos"], "reg": reg[p], "dec": dec[p]}).write_parquet(f"{D}/work/annot_q29/{c}.parquet")
print(c, len(tx), "MANE transcripts", {k: int(((reg[p] & b) > 0).sum()) for k, b in (("utr5", 1), ("utr3", 2), ("prom", 4), ("splr", 8))},
      "cds_dec", int((dec[p] > 0).sum()), "mane_cds_tx_without_loeuf", sum(1 for t, r in tx.items() if r["CDS"] and t not in dec_of))
