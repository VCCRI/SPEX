#!/usr/bin/env python3
"""Exon-distance versions of C11, one chromosome.

  dnm_cells.py CHROM [test | MODEL]   (MODEL fills a third slot, e.g. C11dn -> work/q32_c11dn/)

Versions: C11 (E0); C11 with the exonic and <=200 bp exd6 coefficients replaced by the 201-1000 bp ones at apply time (E2); with
MODEL, that model's fit (E3; test puts C11 there).
V1 (de novo offsets) is built in v1_export.py from C11's sums and the export's ea/eb.
dbin: 0 intergenic (exd 0, not in a gene), 1 exonic, then distance to the nearest exon (build_featr.exon_dist) 2 1-10, 3 11-50,
4 51-200, 5 201-500, 6 501-1000, 7 1001-5000, 8 > 5000 bp.
Outputs, work/q32/:
  cells_chrN.parquet  all rows, by fold x dbin x sub6 x tcls x t (t = fold the params were trained on, both t for every row, so the training
                      fold's in-sample sums are there for V1): n, O = de novo count (dnm), E0 / E2 [/ E3] = sum of m per version
  ll_chrN.parquet     held-out N1 rows by block: n3, nobs, ll3_v, llobs_v per version
  dn_chrN.parquet     de novo rows (dnm > 0): pos, ref_g, alt_g, sub6, tcls, dbin, fold, dnm
work/export_q32/chrN.parquet: work/export_q31 rows (observed SNVs, held-out fold) plus phat_c11in, phat_c11nx (MODEL runs only) and, for V1,
                      sub6, exd, ea (C11 layer-A predictor), eb, tcls; phat_c11 is recomputed and checked against export_q31.
"""
import copy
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

D = os.path.dirname(os.path.abspath(__file__))
chrom = int(sys.argv[1])
c = f"chr{chrom}"
held = chrom % 2
SLICE = 5_000_000
V3 = None
OUT = f"{D}/work"
if len(sys.argv) > 2 and sys.argv[2] == "test":   # code-path test: refit slot = C11, outputs under work/test
    V3, OUT = "C11", f"{D}/work/test"
elif len(sys.argv) > 2:   # another model in the refit slot (C11dn, joint de novo fit), outputs under work/q32_<model>
    V3, OUT = sys.argv[2], f"{D}/work/q32_{sys.argv[2].lower()}"
EDGES = [10, 50, 200, 500, 1000, 5000]

par = {}
for t in (0, 1):
    p0 = json.load(open(f"{D}/work/fit/C11_f{t}/params.json"))
    p2 = copy.deepcopy(p0)
    w = np.asarray(p2["A"]["exd6"]).reshape(6, 6)
    w[1:3] = w[3]
    p2["A"]["exd6"] = w.ravel().tolist()
    par[t] = {0: p0, 2: p2}
    if V3:
        par[t][3] = json.load(open(f"{D}/work/fit/{V3}_f{t}/params.json"))
    for v in par[t]:
        tr = par[t][v]["train"]
        assert (tr["col"], tr["val"], tr.get("weight_col"), tr.get("ref", "n1")) == ("fold", t, None, "n1"), tr
V = tuple(par[0])

fp = f"{D}/work/feat11/{c}.parquet"
pf = pq.ParquetFile(fp)
need = sorted({f for t in par for p in par[t].values() for f in list(p["A"]) + list(p["B"])} | {"tcls", "exd6", "gstate"})
xcols = sorted(set(need) - set(pf.schema_arrow.names))
cols = sorted((set(need) - set(xcols)) | {"pos", "sub6", "ctx7", "outcome", "dnm", "n1", "fold", "block"})
side = features_x.AlignedSide(features_x.side_path(fp), xcols, SLICE)
L = int(pq.read_table(fp, columns=["pos"])["pos"].to_numpy().max()) + 2000
_, _, st, en, _, _ = build_featr.gene_maps(c, L)
seq = read_chrom(c)
ex31 = pl.read_parquet(f"{D}/work/export_q31/{c}.parquet", columns=["pos", "alt_g", "phat_c11"])


def lin(df, w):
    out = np.zeros(df.height)
    for f, v in w.items():
        out += np.asarray(v)[df[f].to_numpy().astype(np.int64)]
    return out


cells, lls, dns, exps = [], [], [], []
off = 0
for batch in pf.iter_batches(batch_size=SLICE, columns=cols):
    df = features_x.attach(pl.from_arrow(batch), side.take(batch.num_rows), xcols)
    p = df["pos"].to_numpy().astype(np.int64)
    exd = df["exd6"].to_numpy().astype(np.int64) // 6
    dist = build_featr.exon_dist(p, st, en)
    gene = df["gstate"].to_numpy() > 0
    assert (exd == np.select([~gene, dist == 0, dist <= 200, dist <= 1000, dist <= 5000], [0, 1, 2, 3, 4], 5)).all()
    dbin = np.where(~gene, 0, np.where(dist == 0, 1, 2 + np.searchsorted(EDGES, dist, side="left")))
    fold = df["fold"].to_numpy()
    df = df.with_columns(pl.Series("dbin", dbin.astype(np.int8)))
    for t in (0, 1):
        k = df.select("fold", "dbin", "sub6", "tcls", "dnm").with_columns(pl.lit(t, pl.Int8).alias("t"),
            *[pl.Series(f"E{v}", np.exp(np.clip(par[t][v]["a0"] + lin(df, par[t][v]["A"]), -30, 15))) for v in V])
        cells.append(k.group_by("fold", "dbin", "sub6", "tcls", "t").agg(pl.len().alias("n"), pl.col("dnm").cast(pl.Int64).sum().alias("O"),
                                                                 *[pl.col(f"E{v}").sum() for v in V]))

    h = df.filter(pl.col("fold") == held)
    pr = {v: apply_eval.predict(h, par[1 - held][v]) for v in V}
    y = h["outcome"].to_numpy()
    n1 = h["n1"].to_numpy() == 1
    assert not (n1 & (h["dbin"].to_numpy() >= 1) & (h["dbin"].to_numpy() <= 5)).any()   # V1 family = C11 on N1
    obs = y > 0
    ll = {"block": h["block"].to_numpy()[n1], "nobs": obs[n1].astype(np.int64)}
    for v in V:
        q = pr[v]
        ll[f"ll3_{v}"] = np.where(y == 0, q["lp0"], np.where(y == 1, q["lp1"], q["lp2"]))[n1]
        ll[f"llobs_{v}"] = np.where(obs, np.where(y == 1, np.log(np.maximum(q["phat"], 1e-300)), np.log(np.maximum(1 - q["phat"], 1e-300))), 0.0)[n1]
    lls.append(pl.DataFrame(ll).group_by("block").agg(pl.len().alias("n3"), pl.all().sum()))

    o = h.filter(pl.Series(obs))
    _, alt = score_imaps.unfold(o, seq)
    po = par[1 - held][0]
    exps.append(o.select(pl.col("pos").cast(pl.Int32), "sub6", "dbin", (pl.col("exd6") // 6).cast(pl.Int8).alias("exd"), pl.col("tcls").cast(pl.Int8)).with_columns(
        pl.Series("alt_g", alt.astype(np.int8)),
        *[pl.Series(f"phat_{nm}", pr[v]["phat"][obs].astype(np.float32)) for v, nm in ((0, "c11"), (2, "c11in"), (3, "c11nx")) if v in V],
        pl.Series("ea", (po["a0"] + lin(o, po["A"])).astype(np.float32)), pl.Series("eb", (po["b0"] + lin(o, po["B"])).astype(np.float32))))

    dn = df.filter(pl.col("dnm") > 0)
    if dn.height:
        rg, ag = score_imaps.unfold(dn, seq)
        dns.append(dn.select("pos", "sub6", "tcls", "dbin", "fold", "dnm").with_columns(pl.Series("ref_g", rg.astype(np.int8)),
                                                                               pl.Series("alt_g", ag.astype(np.int8))))
    off += df.height
side.finish()
assert off == pf.metadata.num_rows

ex = pl.concat(exps)
assert ex.height == ex31.height and (ex["pos"] == ex31["pos"]).all() and (ex["alt_g"] == ex31["alt_g"]).all(), c
dmax = float((ex["phat_c11"] - ex31["phat_c11"]).abs().max())
assert dmax < 1e-5, dmax
os.makedirs(f"{OUT}/q32", exist_ok=True)
os.makedirs(f"{OUT}/export_q32", exist_ok=True)
pl.concat(cells).group_by("fold", "dbin", "sub6", "tcls", "t").agg(pl.all().sum()).write_parquet(f"{OUT}/q32/cells_{c}.parquet")
pl.concat(lls).group_by("block").agg(pl.all().sum()).write_parquet(f"{OUT}/q32/ll_{c}.parquet")
pl.concat(dns).write_parquet(f"{OUT}/q32/dn_{c}.parquet")
ex.write_parquet(f"{OUT}/export_q32/{c}.parquet", compression="zstd")
print(c, off, "rows,", ex.height, "observed held-out, max |phat_c11 - q31|", dmax, flush=True)
