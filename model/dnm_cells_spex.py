#!/usr/bin/env python3
"""Held-out de novo cells for V1ss, one chromosome, in the layout of dnm_cells_comparison.py so dnm_distance_report.py can join them.

  dnm_cells_spex.py CHROM

Held-out rows of work/feat11ss (fold == chrom % 2), params work/fit/V1ss_f{1 - fold} (C11ss + V1 fine offsets via dbc7).
-> work/q41/cells_chrN.parquet by fold x dbin x reg10 x sub6 x tcls: n, O, E_v1ss
"""
import json
import os
import sys

import numpy as np
import polars as pl
import pyarrow.parquet as pq

import apply_eval
import build_featr
import features_x

os.chdir(os.path.dirname(os.path.abspath(__file__)))
chrom = int(sys.argv[1])
c = f"chr{chrom}"
held = chrom % 2
t = 1 - held
EDGES = [10, 50, 200, 500, 1000, 5000]
par = json.load(open(f"work/fit/V1ss_f{t}/params.json"))
assert (par["train"]["col"], par["train"]["val"]) == ("fold", t)

fp = f"work/feat11ss/{c}.parquet"
pf = pq.ParquetFile(fp)
need = set(par["A"]) | set(par["B"]) | {"tcls", "gstate", "reg10", par["spec"]["theta_class"]}
xcols = sorted(need - set(pf.schema_arrow.names))
cols = sorted((need - set(xcols)) | {"pos", "sub6", "dnm", "fold"})
side = features_x.AlignedSide(features_x.side_path(fp), xcols, 5_000_000)
L = int(pq.read_table(fp, columns=["pos"])["pos"].to_numpy().max()) + 2000
_, _, st, en, _, _ = build_featr.gene_maps(c, L)

cells = []
n = 0
for batch in pf.iter_batches(batch_size=5_000_000, columns=cols):
    df = features_x.attach(pl.from_arrow(batch), side.take(batch.num_rows), xcols)
    n += df.height
    df = df.filter(pl.col("fold") == held)
    if df.height == 0:
        continue
    dist = build_featr.exon_dist(df["pos"].to_numpy().astype(np.int64), st, en)
    gene = df["gstate"].to_numpy() > 0
    db = np.where(~gene, 0, np.where(dist == 0, 1, 2 + np.searchsorted(EDGES, dist, side="left"))).astype(np.int8)
    m = apply_eval.predict(df, par)["m"]
    k = df.select("fold", "reg10", "sub6", "tcls", "dnm").with_columns(pl.Series("dbin", db), pl.Series("E_v1ss", m))
    cells.append(k.group_by("fold", "dbin", "reg10", "sub6", "tcls").agg(pl.len().alias("n"), pl.col("dnm").cast(pl.Int64).sum().alias("O"),
                                                                         pl.col("E_v1ss").sum()))
side.finish()
assert n == pf.metadata.num_rows
os.makedirs("work/q41", exist_ok=True)
pl.concat(cells).group_by("fold", "dbin", "reg10", "sub6", "tcls").agg(pl.all().sum()).write_parquet(f"work/q41/cells_{c}.parquet")
print(c, n, "rows", flush=True)
