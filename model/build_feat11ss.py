#!/usr/bin/env python3
"""V1ss side table: gene state with same-strand overlaps treated as single genes, one chromosome.

  build_feat11ss.py CHROM

work/feat11ss/{,sample_}chrN.parquet    symlinks to the files behind work/featr (as work/feat11)
work/feat11ss_x/chrN.parquet            work/feat11v5_x columns (incl. dbc7), gstate / testis / gtest / gtest6 / gs7 recoded
work/feat11ss_x/sample_chrN.parquet     work/feat11_x sample columns, recoded the same way
work/feat11ss_x/chrN.json               counts of old x new gstate (all rows, N1 rows), checks

Recoding: a position inside >= 2 GENCODE v49 genes that all lie on one strand gets coding / template as a
single gene would (features_x.py convention), with the testis level of the highest-TPM covering gene (GTEx v8, missing -> 0).
Positions inside genes on both strands stay gstate 3 (testis 0, gtest 1). Rows with 0 or 1 covering gene are unchanged (asserted).
"""
import json
import os
import sys

import numpy as np
import polars as pl

import features_x

D = os.path.dirname(os.path.abspath(__file__))
os.chdir(D)
c = f"chr{int(sys.argv[1])}"
for d in ("work/feat11ss", "work/feat11ss_x"):
    os.makedirs(d, exist_ok=True)

g = features_x.genes(c)
gix = features_x.GeneIndex(g)
s, e = g["s"].to_numpy(), g["e"].to_numpy()
tpm = g["Testis"].fill_null(0.0).to_numpy().astype(float)
bp = np.unique(np.concatenate([s, e]))
segmax = np.zeros(len(bp))   # max testis TPM over genes covering [bp[i], bp[i+1])
i0, i1 = np.searchsorted(bp, s), np.searchsorted(bp, e)
for a, b, t in zip(i0, i1, tpm):
    np.maximum(segmax[a:b], t, out=segmax[a:b])
ref = features_x.read_fasta_chrom(features_x.FASTA, c)

rep = {"chrom": c, "genes": gix.n}
for kind, base in (("", f"work/feat11v5_x/{c}.parquet"), ("sample_", f"work/feat11_x/sample_{c}.parquet")):
    src = os.path.realpath(f"work/featr/{kind}{c}.parquet")
    link = f"work/feat11ss/{kind}{c}.parquet"
    if not os.path.lexists(link):
        os.symlink(src, link)
    assert os.path.realpath(link) == src, link
    x = pl.read_parquet(base)
    m = pl.read_parquet(src, columns=["pos", "sub6", "tcls", "n1"])
    assert x.height == m.height and (x["pos"] == m["pos"]).all() and (x["sub6"] == m["sub6"]).all(), kind

    p0 = x["pos"].to_numpy().astype(np.int64) - 1
    sub6 = x["sub6"].to_numpy().astype(np.int64)
    n, npl, _ = gix.query(p0)
    rp = features_x.B2C[ref[p0]]
    ac_plus = (rp == 0) | (rp == 1)
    same = (n >= 2) & ((npl == 0) | (npl == n))
    old = x["gstate"].to_numpy().astype(np.int64)
    assert ((n == 0) == (old == 0)).all() and ((n >= 2) == (old == 3)).all(), kind
    seg = np.searchsorted(bp, p0, side="right") - 1
    tl = np.searchsorted([1, 10, 50], segmax[np.clip(seg, 0, None)], side="right") + 1
    gstate = np.where(same, np.where(ac_plus == (npl > 0), 1, 2), old)
    testis = np.where(same, tl, x["testis"].to_numpy())
    gtest = np.where(gstate == 0, 0, np.where(gstate == 3, 1, np.where(gstate == 1, 1 + testis, 5 + testis)))
    unch = ~same
    assert (gtest[unch] == x["gtest"].to_numpy()[unch]).all(), kind
    cls7 = np.where(m["tcls"].to_numpy() == 0, 6, sub6)
    gs7 = gstate * 7 + cls7
    assert (gs7[unch] == x["gs7"].to_numpy()[unch]).all(), kind
    out = x.with_columns(pl.Series("gstate", gstate.astype(np.int8)), pl.Series("testis", testis.astype(np.int8)),
                         pl.Series("gtest", gtest.astype(np.int8)), pl.Series("gtest6", (gtest * 6 + sub6).astype(np.int16)),
                         pl.Series("gs7", gs7.astype(np.int8)))
    assert out.schema == x.schema
    tmp = f"work/feat11ss_x/{kind}{c}.parquet.tmp"
    out.write_parquet(tmp, compression="zstd", row_group_size=2_000_000)
    os.replace(tmp, f"work/feat11ss_x/{kind}{c}.parquet")
    n1 = m["n1"].to_numpy() == 1
    rep[kind or "full"] = {"rows": out.height, "same_strand_multi": int(same.sum()), "antisense_multi": int(((n >= 2) & ~same).sum()),
                           "n1_same_strand_multi": int((same & n1).sum()), "n1_antisense_multi": int((~same & (n >= 2) & n1).sum()),
                           "n1": int(n1.sum()), "testis_levels_same": np.bincount(tl[same], minlength=5).tolist()}
    print(c, kind or "full", rep[kind or "full"], flush=True)
json.dump(rep, open(f"work/feat11ss_x/{c}.json", "w"), indent=1)
