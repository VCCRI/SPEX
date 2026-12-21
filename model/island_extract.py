#!/usr/bin/env python3
"""Island refit, step 1: observed SNVs in CpG islands (cgi6 >= 12) and in GC-rich non-island sequence (local GC of 101 bp
>= 0.6), one chromosome -> work/q49/rows_chrN.parquet.

For each row, under the current V1ss params of both folds (f0, f1): ea (log m), ebr (logit pi without the cgi6 term), th; plus the
cgi6 level, outcome, n1, ie (export_v1, same observed order), prom (TSS within 1 kb), strand (gstate), dir (direction class), gcb.
island_refit.py refits the island half of cgi6 from these rows (training fold t uses f{t}; held-out rows use f{1-t}).

  island_extract.py CHROM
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
par = {t: json.load(open(f"work/fit/V1ss_f{t}/params.json")) for t in (0, 1)}
assert all(par[t]["train"]["val"] == t and "island_refit" not in par[t]["train"] for t in (0, 1))
fp = f"work/feat11ss/{c}.parquet"
pf = pq.ParquetFile(fp)
need = set(par[0]["A"]) | set(par[0]["B"]) | {"tcls", "cgi6", "tss6", "gstate", par[0]["spec"]["theta_class"]}
xcols = sorted(need - set(pf.schema_arrow.names))
cols = sorted((need - set(xcols)) | {"pos", "sub6", "ctx7", "fold", "outcome", "n1"})
side = features_x.AlignedSide(features_x.side_path(fp), xcols, 5_000_000)
seq = read_chrom(c)
L = len(seq)
gc = np.concatenate([[0], np.cumsum((seq == 1) | (seq == 2))])
ev = pl.read_parquet(f"work/export_v1/{c}.parquet", columns=["pos", "alt_g", "ie"])
out, n, nobs = [], 0, 0
for batch in pf.iter_batches(batch_size=5_000_000, columns=cols):
    df = features_x.attach(pl.from_arrow(batch), side.take(batch.num_rows), xcols)
    n += df.height
    assert (df["fold"] == chrom % 2).all()
    o = df["outcome"].to_numpy() > 0
    oi = np.full(df.height, -1)
    oi[o] = np.arange(nobs, nobs + int(o.sum()))
    nobs += int(o.sum())
    p0 = df["pos"].to_numpy().astype(np.int64) - 1
    lg = (gc[np.minimum(p0 + 51, L)] - gc[np.maximum(p0 - 50, 0)]) / 101
    isl = df["cgi6"].to_numpy() >= 12
    keep = o & (isl | (lg >= 0.6))
    if not keep.any():
        continue
    df, lg, oi = df.filter(pl.Series(keep)), lg[keep], oi[keep]
    dr = np.array([4, 6, 1, 5, 0, 3])[df["sub6"].to_numpy()]
    dr = np.where(df["tcls"].to_numpy() == 0, 2, dr)
    _, alt = score_imaps.unfold(df, seq)
    k = df.select("pos", (pl.col("cgi6") >= 12).cast(pl.Int8).alias("cgi"), pl.col("cgi6").cast(pl.Int8), "outcome",
                  pl.col("n1").cast(pl.Int8), (pl.col("tss6") // 6 == 0).cast(pl.Int8).alias("prom"),
                  pl.col("gstate").cast(pl.Int8).alias("strand")).with_columns(
        pl.Series("alt_g", alt.astype(np.int8)), pl.Series("oi", oi), pl.Series("dir", dr.astype(np.int8)),
        pl.Series("gcb", np.digitize(lg, [0.35, 0.5, 0.6]).astype(np.int8)))
    for t in (0, 1):
        q = dict(par[t], B={f: w for f, w in par[t]["B"].items() if f != "cgi6"})
        r = apply_eval.predict(df, par[t])
        ea = np.full(df.height, q["a0"])
        for f, w in q["A"].items():
            ea += np.asarray(w)[df[f].to_numpy().astype(np.int64)]
        ebr = np.full(df.height, q["b0"])
        for f, w in q["B"].items():
            ebr += np.asarray(w)[df[f].to_numpy().astype(np.int64)]
        th = np.exp(np.clip(np.log(np.asarray(q["theta"])), -12, 6))[df[q["spec"]["theta_class"]].to_numpy().astype(np.int64)]
        k = k.with_columns(pl.Series(f"ea{t}", ea), pl.Series(f"ebr{t}", ebr), pl.Series(f"th{t}", th), pl.Series(f"phat{t}", r["phat"]))
    out.append(k)
side.finish()
assert n == pf.metadata.num_rows and nobs == ev.height, (n, nobs, ev.height)
d = pl.concat(out)
e = ev[d["oi"].to_numpy()]
assert (e["pos"] == d["pos"]).all() and (e["alt_g"] == d["alt_g"]).all()
d = d.with_columns(e["ie"], pl.lit(chrom, pl.Int8).alias("chrom"))
os.makedirs("work/q49", exist_ok=True)
d.write_parquet(f"work/q49/rows_{c}.parquet")
print(c, n, "rows;", d.height, "kept;", int(d["cgi"].sum()), "island;", d.filter((pl.col("cgi") == 1) & (pl.col("n1") == 1)).height,
      "N1 island", flush=True)
