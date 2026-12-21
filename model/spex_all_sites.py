#!/usr/bin/env python3
"""V1ss (the released SPEX) on every possible SNV, one chromosome, in the work/v1fine/chrN layout.

  spex_all_sites.py CHROM

All rows of work/feat11ss (possible SNVs after the site filters) -> work/v1ss/all_chrN.parquet: pos, alt_g (A0 C1 G2 T3), outcome
(0 unobserved, 1 singleton, 2 AC >= 2), dbin, m_ho, phat_ho (params V1ss_f{1 - chrom % 2}: the fold fit that did not see this
chromosome, per-fold offsets), m_rel, phat_rel (V1ssrel_f{1 - chrom % 2}, release offsets). The observed rows are checked against
work/v1ss/obs_chrN (from export_caps.py, same params).
"""
import json
import os
import sys

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

import apply_eval
import build_featr
import features_x
import score_imaps
from build_sites import read_chrom

os.chdir(os.path.dirname(os.path.abspath(__file__)))
chrom = int(sys.argv[1])
c = f"chr{chrom}"
t = 1 - chrom % 2
EDGES = [10, 50, 200, 500, 1000, 5000]
par = {nm: json.load(open(f"work/fit/{m}_f{t}/params.json")) for nm, m in (("ho", "V1ss"), ("rel", "V1ssrel"))}
for p in par.values():
    assert (p["train"]["col"], p["train"]["val"]) == ("fold", t)

fp = f"work/feat11ss/{c}.parquet"
pf = pq.ParquetFile(fp)
need = {"tcls", "gstate"} | {k for p in par.values() for k in set(p["A"]) | set(p["B"]) | {p["spec"]["theta_class"]}}
xcols = sorted(need - set(pf.schema_arrow.names))
cols = sorted((need - set(xcols)) | {"pos", "sub6", "ctx7", "outcome"})
side = features_x.AlignedSide(features_x.side_path(fp), xcols, 5_000_000)
L = int(pq.read_table(fp, columns=["pos"])["pos"].to_numpy().max()) + 2000
_, _, st, en, _, _ = build_featr.gene_maps(c, L)
seq = read_chrom(c)

tmp = f"work/v1ss/all_{c}.parquet.tmp"
wr, obs, n = None, [], 0
for batch in pf.iter_batches(batch_size=5_000_000, columns=cols):
    df = features_x.attach(pl.from_arrow(batch), side.take(batch.num_rows), xcols)
    p = df["pos"].to_numpy().astype(np.int64)
    dist = build_featr.exon_dist(p, st, en)
    db = np.where(df["gstate"].to_numpy() == 0, 0, np.where(dist == 0, 1, 2 + np.searchsorted(EDGES, dist, side="left"))).astype(np.int8)
    _, alt = score_imaps.unfold(df, seq)
    y = df["outcome"].to_numpy().astype(np.int8)
    out = {"pos": pa.array(p.astype(np.int32)), "alt_g": pa.array(alt.astype(np.int8)), "outcome": pa.array(y), "dbin": pa.array(db)}
    for nm, pr in par.items():
        r = apply_eval.predict(df, pr)
        out[f"m_{nm}"] = pa.array(r["m"].astype(np.float32))
        out[f"phat_{nm}"] = pa.array(r["phat"].astype(np.float32))
    tb = pa.table(out)
    if wr is None:
        wr = pq.ParquetWriter(tmp, tb.schema, compression="zstd")
    wr.write_table(tb)
    k = y > 0
    obs.append(pl.DataFrame({"pos": p[k].astype(np.int32), "alt_g": alt[k].astype(np.int8),
                             "phat_ho": out["phat_ho"].to_numpy()[k], "phat_rel": out["phat_rel"].to_numpy()[k]}))
    n += df.height
side.finish()
wr.close()
assert n == pf.metadata.num_rows
o = pl.concat(obs)
ex = pl.read_parquet(f"work/v1ss/obs_{c}.parquet")
assert o.height == ex.height and (o["pos"] == ex["pos"]).all() and (o["alt_g"] == ex["alt_g"]).all(), c
d = [float((o[x] - ex[x]).abs().max()) for x in ("phat_ho", "phat_rel")]
assert max(d) < 1e-5, d
os.replace(tmp, f"work/v1ss/all_{c}.parquet")
print(c, n, "rows,", o.height, "observed; max |phat - obs file| ho, rel", d, flush=True)
