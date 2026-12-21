#!/usr/bin/env python3
"""Island refit of the comparison models (C11, V1, V4 = C11dn, V5), step 1: observed SNVs in CpG islands (cgi6 >= 12), one
chromosome -> work/q50/rows_chrN.parquet.

As island_extract.py but on work/feat11 under C11_f{t} and C11dn_f{t} (t = 0, 1): ea, ebr (logit pi without cgi6), th, phat per base
and t; plus cgi6, outcome, n1, oi (index among the chromosome's observed SNVs = row of work/export_q31 / export_q32), dbin and
cls7 (export_q32; for the V1 / V5 offsets), ie, cls, single, block (export_q31).

  island_extract_comparison.py CHROM
"""
import json
import os
import sys

import numpy as np
import polars as pl
import pyarrow.parquet as pq

import apply_eval
import features_x
import score_imaps
from build_sites import read_chrom

os.chdir(os.path.dirname(os.path.abspath(__file__)))
chrom = int(sys.argv[1])
c = f"chr{chrom}"
BASES = ("C11", "C11dn")
par = {(b, t): json.load(open(f"work/fit/{b}_f{t}/params.json")) for b in BASES for t in (0, 1)}
assert all(par[k]["train"]["val"] == k[1] and "island_refit" not in par[k]["train"] for k in par)
fp = f"work/feat11/{c}.parquet"
pf = pq.ParquetFile(fp)
need = set().union(*[set(p["A"]) | set(p["B"]) | {p["spec"]["theta_class"]} for p in par.values()])
xcols = sorted(need - set(pf.schema_arrow.names))
cols = sorted((need - set(xcols)) | {"pos", "sub6", "fold", "outcome", "n1"})
side = features_x.AlignedSide(features_x.side_path(fp), xcols, 5_000_000)
seq = read_chrom(c)
ex = pl.read_parquet(f"work/export_q32/{c}.parquet", columns=["pos", "alt_g", "dbin", "sub6", "tcls", "phat_c11"])
eq = pl.read_parquet(f"work/export_q31/{c}.parquet", columns=["pos", "alt_g", "cls", "ie", "single", "block"])
assert ex.height == eq.height and (ex["pos"] == eq["pos"]).all() and (ex["alt_g"] == eq["alt_g"]).all()
out, n, nobs = [], 0, 0
for batch in pf.iter_batches(batch_size=5_000_000, columns=cols):
    df = features_x.attach(pl.from_arrow(batch), side.take(batch.num_rows), xcols)
    n += df.height
    assert (df["fold"] == chrom % 2).all()
    o = df["outcome"].to_numpy() > 0
    oi = np.full(df.height, -1)
    oi[o] = np.arange(nobs, nobs + int(o.sum()))
    nobs += int(o.sum())
    keep = o & (df["cgi6"].to_numpy() >= 12)
    if not keep.any():
        continue
    df, oi = df.filter(pl.Series(keep)), oi[keep]
    _, alt = score_imaps.unfold(df, seq)
    k = df.select("pos", pl.col("cgi6").cast(pl.Int8), "outcome", pl.col("n1").cast(pl.Int8)).with_columns(
        pl.Series("alt_g", alt.astype(np.int8)), pl.Series("oi", oi))
    for (b, t), p in par.items():
        q = dict(p, B={f: w for f, w in p["B"].items() if f != "cgi6"})
        r = apply_eval.predict(df, p)
        ea = np.full(df.height, q["a0"])
        for f, w in q["A"].items():
            ea += np.asarray(w)[df[f].to_numpy().astype(np.int64)]
        ebr = np.full(df.height, q["b0"])
        for f, w in q["B"].items():
            ebr += np.asarray(w)[df[f].to_numpy().astype(np.int64)]
        th = np.exp(np.clip(np.log(np.asarray(q["theta"])), -12, 6))[df[q["spec"]["theta_class"]].to_numpy().astype(np.int64)]
        k = k.with_columns(pl.Series(f"ea_{b}{t}", ea), pl.Series(f"ebr_{b}{t}", ebr), pl.Series(f"th_{b}{t}", th),
                           pl.Series(f"phat_{b}{t}", r["phat"]))
    out.append(k)
side.finish()
assert n == pf.metadata.num_rows and nobs == ex.height, (n, nobs, ex.height)
d = pl.concat(out)
i = d["oi"].to_numpy()
e, f = ex[i], eq[i]
assert (e["pos"] == d["pos"]).all() and (e["alt_g"] == d["alt_g"]).all()
h = 1 - chrom % 2
assert np.abs(e["phat_c11"].to_numpy() - d[f"phat_C11{h}"].to_numpy()).max() < 1e-5
d = d.with_columns(e["dbin"], pl.when(e["tcls"] == 0).then(6).otherwise(e["sub6"]).cast(pl.Int8).alias("cls7"),
                   f["cls"], f["ie"], f["single"], f["block"], pl.lit(chrom, pl.Int8).alias("chrom"))
os.makedirs("work/q50", exist_ok=True)
d.write_parquet(f"work/q50/rows_{c}.parquet")
print(c, n, "rows;", d.height, "island observed;", int(d["n1"].sum()), "N1", flush=True)
