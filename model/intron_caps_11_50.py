#!/usr/bin/env python3
"""Held-out CAPS of non-N1 intronic SNVs 11-50 bp from an exon under C11, V1 and V1ss, all rows and ie == 2, 1-Mb block SE.
C11 and V1 phat with the refitted island levels (work/q50/obs). Rows and distance as intron_dist_caps.py (dbins 11-20 + 21-50); V1ss phat from work/v1ss/obs (phat_ho).
-> notes/q41_intron_11_50.tsv
"""
import os

import numpy as np
import polars as pl

import build_featr

os.chdir(os.path.dirname(os.path.abspath(__file__)))
M = ["C11", "V1", "V1ss"]
parts = []
for c in range(1, 23):
    e = pl.read_parquet(f"work/export_v1/chr{c}.parquet", columns=["pos", "alt_g", "cls", "n1", "ie", "single", "block", "phat_v1"])
    q = pl.read_parquet(f"work/q50/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_c11", "phat_v1"])
    s = pl.read_parquet(f"work/v1ss/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_ho"])
    for x in (q, s):
        assert e.height == x.height and (e["pos"] == x["pos"]).all() and (e["alt_g"] == x["alt_g"]).all(), c
    assert s["phat_ho"].null_count() == 0 and s["phat_ho"].is_nan().sum() == 0, c
    L = int(e["pos"].max()) + 2000
    e = e.with_columns(q["phat_c11"], q["phat_v1"], s["phat_ho"].alias("phat_v1ss")).filter((pl.col("cls") == 5) & (pl.col("n1") == 0))
    _, _, st, en, _, _ = build_featr.gene_maps(f"chr{c}", L)
    dist = build_featr.exon_dist(e["pos"].to_numpy().astype(np.int64), st, en)
    e = e.filter(pl.Series((dist >= 11) & (dist <= 50))).with_columns(pl.lit(c).alias("chrom"))
    parts.append(e.group_by("ie", "chrom", "block").agg(pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
                                                        *[pl.col(f"phat_{m.lower()}").cast(pl.Float64).sum().alias(f"E_{m}") for m in M]))
    print("chr", c, e.height, flush=True)
d = pl.concat(parts)
rows = []
for rset, rf in (("all", pl.lit(True)), ("pass", pl.col("ie") == 2)):
    b = d.filter(rf).group_by("chrom", "block").agg(pl.all().exclude("ie").sum())
    n = int(b["n"].sum())
    for m in M:
        caps = float((b["O"].sum() - b[f"E_{m}"].sum()) / n)
        u = ((b["O"] - b[f"E_{m}"]).to_numpy() - b["n"].to_numpy() * caps) / n
        rows.append({"group": "intronic non-N1, 11-50 bp", "rows": rset, "model": m, "n": n, "caps": caps,
                     "se_block": float(np.sqrt(len(u) / (len(u) - 1) * (u ** 2).sum()))})
t = pl.DataFrame(rows)
t.write_csv("notes/q41_intron_11_50.tsv", separator="\t")
with pl.Config(float_precision=5):
    print(t)
