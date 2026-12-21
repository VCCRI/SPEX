#!/usr/bin/env python3
"""Side table for V5 as an ordinary parameter set: work/feat11_x columns plus dbc7, one chromosome.

  build_dbc7.py CHROM    -> work/feat11v5_x/chrN.parquet (+ symlink work/feat11v5/chrN.parquet -> the feat11 main file)

dbc7 = dbin * 7 + cls7 for dbin 1-5 (exonic, 1-10, 11-50, 51-200, 201-500 bp from the nearest GENCODE v49 exon, as dnm_cells.py;
cls7 = sub6, CpG C>T (tcls 0) = 6), else 0; 42 levels. V5 params put the
per-fold de novo offsets on these levels with weight 0 on levels 0-6.
"""
import os
import sys

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

import build_featr
import features_x

os.chdir(os.path.dirname(os.path.abspath(__file__)))
c = f"chr{int(sys.argv[1])}"
EDGES = [10, 50, 200, 500, 1000, 5000]
fp = f"work/feat11/{c}.parquet"
pf = pq.ParquetFile(fp)
sp = features_x.side_path(fp)
scols = [k for k in pq.ParquetFile(sp).schema_arrow.names if k not in ("pos", "sub6")]
side = features_x.AlignedSide(sp, scols, 5_000_000)
L = int(pq.read_table(fp, columns=["pos"])["pos"].to_numpy().max()) + 2000
_, _, st, en, _, _ = build_featr.gene_maps(c, L)
os.makedirs("work/feat11v5_x", exist_ok=True)
os.makedirs("work/feat11v5", exist_ok=True)
tmp = f"work/feat11v5_x/{c}.parquet.tmp"
wr, n = None, 0
for batch in pf.iter_batches(batch_size=5_000_000, columns=["pos", "sub6", "tcls"]):
    df = pl.from_arrow(batch)
    s = side.take(batch.num_rows)
    assert (s["pos"] == df["pos"]).all()
    p = df["pos"].to_numpy().astype(np.int64)
    dist = build_featr.exon_dist(p, st, en)
    gene = s["gstate"].to_numpy() > 0
    db = np.where(~gene, 0, np.where(dist == 0, 1, 2 + np.searchsorted(EDGES, dist, side="left")))
    k7 = np.where(df["tcls"].to_numpy() == 0, 6, df["sub6"].to_numpy())
    code = np.where((db >= 1) & (db <= 5), db * 7 + k7, 0).astype(np.int8)
    tb = s.with_columns(pl.Series("dbc7", code)).to_arrow()
    if wr is None:
        wr = pq.ParquetWriter(tmp, tb.schema, compression="zstd")
    wr.write_table(tb)
    n += df.height
side.finish()
wr.close()
assert n == pf.metadata.num_rows
os.replace(tmp, f"work/feat11v5_x/{c}.parquet")
link = f"work/feat11v5/{c}.parquet"
if not os.path.islink(link):
    os.symlink(os.path.realpath(fp), link)
print(c, n, "rows", flush=True)
