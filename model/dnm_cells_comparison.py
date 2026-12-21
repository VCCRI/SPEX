#!/usr/bin/env python3
"""Held-out cells for C11, V1 fine, V4 (C11dn) and V5 (hybrid), one chromosome.

  dnm_cells_comparison.py CHROM

Held-out rows only (fold == chrom % 2), each version's params from the other fold. V1 fine / V5 add the per-fold offsets of
work/v1fine / work/v1fine_c11dn offsets.tsv (set t) to layer A of C11 / C11dn by dbin (1-5) x cls7, as dnm_offsets.py.
Outputs, work/q34/:
  cells_chrN.parquet  by fold x dbin x reg10 x sub6 x tcls: n, O (de novo count), E_<v> = sum of m
  ll_chrN.parquet     N1 rows by block: n3, nobs, ll3_<v>, llobs_<v> per version (V1 fine = C11 and V5 = V4 on N1, asserted)
The C11 phat of the observed rows is checked against export_q31 (same rows and order).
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
import score_imaps
from build_sites import read_chrom

os.chdir(os.path.dirname(os.path.abspath(__file__)))
chrom = int(sys.argv[1])
c = f"chr{chrom}"
held = chrom % 2
t = 1 - held
EDGES = [10, 50, 200, 500, 1000, 5000]
MOD = {"v0": "C11", "v4": "C11dn"}
par = {v: json.load(open(f"work/fit/{m}_f{t}/params.json")) for v, m in MOD.items()}
for p in par.values():
    assert (p["train"]["col"], p["train"]["val"]) == ("fold", t) and p["spec"] == par["v0"]["spec"]
OFF = {"v1f": ("v0", "work/v1fine"), "v5": ("v4", "work/v1fine_c11dn")}
otab = {}
for v, (_, d) in OFF.items():
    a = np.zeros((9, 7))
    rows = pl.read_csv(f"{d}/offsets.tsv", separator="\t").filter(pl.col("set") == t)
    assert rows.height == 35, (d, rows.height)
    for r in rows.iter_rows(named=True):
        a[r["dbin"], r["cls7"]] = r["off"]
    otab[v] = a
V = ["v0", "v1f", "v4", "v5"]

fp = f"work/feat11/{c}.parquet"
pf = pq.ParquetFile(fp)
need = sorted({f for p in par.values() for f in list(p["A"]) + list(p["B"])} | {"tcls", "gstate", "reg10"})
xcols = sorted(set(need) - set(pf.schema_arrow.names))
cols = sorted((set(need) - set(xcols)) | {"pos", "sub6", "ctx7", "outcome", "dnm", "n1", "fold", "block"})
side = features_x.AlignedSide(features_x.side_path(fp), xcols, 5_000_000)
L = int(pq.read_table(fp, columns=["pos"])["pos"].to_numpy().max()) + 2000
_, _, st, en, _, _ = build_featr.gene_maps(c, L)
seq = read_chrom(c)
ex31 = pl.read_parquet(f"work/export_q31/{c}.parquet", columns=["pos", "alt_g", "phat_c11"])

cells, lls, obs = [], [], []
n = 0
for batch in pf.iter_batches(batch_size=5_000_000, columns=cols):
    df = features_x.attach(pl.from_arrow(batch), side.take(batch.num_rows), xcols)
    n += df.height
    df = df.filter(pl.col("fold") == held)
    if df.height == 0:
        continue
    p = df["pos"].to_numpy().astype(np.int64)
    dist = build_featr.exon_dist(p, st, en)
    gene = df["gstate"].to_numpy() > 0
    db = np.where(~gene, 0, np.where(dist == 0, 1, 2 + np.searchsorted(EDGES, dist, side="left"))).astype(np.int8)
    k7 = np.where(df["tcls"].to_numpy() == 0, 6, df["sub6"].to_numpy()).astype(np.int64)
    pr = {v: apply_eval.predict(df, par[v]) for v in MOD}
    for v, (b, _) in OFF.items():
        o = otab[v][db, k7]
        q = par[b]
        ea = np.full(df.height, q["a0"])
        for f, w in q["A"].items():
            ea += np.asarray(w)[df[f].to_numpy().astype(np.int64)]
        eb = np.full(df.height, q["b0"])
        for f, w in q["B"].items():
            eb += np.asarray(w)[df[f].to_numpy().astype(np.int64)]
        e = np.clip(ea + o, -30, 15)
        eb = np.clip(eb, -20, 20)
        th = np.exp(np.clip(np.log(np.asarray(q["theta"])), -12, 6))[df[q["spec"]["theta_class"]].to_numpy().astype(np.int64)]
        m = np.exp(e)
        l1p = np.log1p(m * th)
        pr[v] = {"m": m, "phat": np.exp(-np.logaddexp(0, -eb) + e - (1 / th + 1) * l1p) / -np.expm1(-l1p / th)}
        assert np.isfinite(pr[v]["phat"]).all()
        assert np.allclose(pr[v]["m"][o == 0], pr[b]["m"][o == 0], rtol=1e-9)
    k = df.select("fold", "reg10", "sub6", "tcls", "dnm").with_columns(pl.Series("dbin", db),
                                                                     *[pl.Series(f"E_{v}", pr[v]["m"]) for v in V])
    cells.append(k.group_by("fold", "dbin", "reg10", "sub6", "tcls").agg(pl.len().alias("n"), pl.col("dnm").cast(pl.Int64).sum().alias("O"),
                                                                         *[pl.col(f"E_{v}").sum() for v in V]))
    y = df["outcome"].to_numpy()
    n1 = df["n1"].to_numpy() == 1
    assert not (n1 & (db >= 1) & (db <= 5)).any()
    ob = y > 0
    ll = {"block": df["block"].to_numpy()[n1], "nobs": ob[n1].astype(np.int64)}
    for v in MOD:
        q = pr[v]
        ll[f"ll3_{v}"] = np.where(y == 0, q["lp0"], np.where(y == 1, q["lp1"], q["lp2"]))[n1]
        ll[f"llobs_{v}"] = np.where(ob, np.where(y == 1, np.log(np.maximum(q["phat"], 1e-300)), np.log(np.maximum(1 - q["phat"], 1e-300))), 0.0)[n1]
    lls.append(pl.DataFrame(ll).group_by("block").agg(pl.len().alias("n3"), pl.all().sum()))
    _, alt = score_imaps.unfold(df.filter(pl.Series(ob)), seq)
    obs.append(pl.DataFrame({"pos": p[ob].astype(np.int32), "alt_g": alt.astype(np.int8), "phat_v0": pr["v0"]["phat"][ob]}))
side.finish()
assert n == pf.metadata.num_rows
o = pl.concat(obs)
assert o.height == ex31.height and (o["pos"] == ex31["pos"]).all() and (o["alt_g"] == ex31["alt_g"]).all(), c
d = float((o["phat_v0"] - ex31["phat_c11"]).abs().max())
assert d < 1e-5, d
os.makedirs("work/q34", exist_ok=True)
pl.concat(cells).group_by("fold", "dbin", "reg10", "sub6", "tcls").agg(pl.all().sum()).write_parquet(f"work/q34/cells_{c}.parquet")
pl.concat(lls).group_by("block").agg(pl.all().sum()).write_parquet(f"work/q34/ll_{c}.parquet")
print(c, n, "rows,", o.height, "observed held-out; max |phat_v0 - export_q31|", d, flush=True)
