#!/usr/bin/env python3
"""V1 fine (C11 + de novo offsets on layer A by exon-distance bin x cls7) on every possible SNV, one chromosome.

  dnm_offsets.py offsets [MODEL]    {OUT}/offsets.tsv from the dnm_cells.py cells (login node, seconds)
  dnm_offsets.py CHROM [MODEL]      {OUT}/chrN.parquet and {OUT}/obs_chrN.parquet (observed rows: pos, alt_g, phat_ho, phat_rel)

MODEL C11 (default): V1 fine, OUT work/v1fine, rates E0 of work/q32/cells. MODEL C11dn: hybrid, the same offsets fitted under the
joint de novo refit C11dn (E3 of work/q32_c11dn/q32/cells), OUT work/v1fine_c11dn.

Offsets log((O + 20) / (Es + 20)) for dbin 1-5 (exonic, 1-10, 11-50, 51-200, 201-500 bp) x cls7 (sub6, CpG C>T apart), as V1 fine
in v1_export.py. set 0 / 1: from the de novos of training fold t under C11_f{t} in-sample (the held-out version, applied to the
other fold); set 2 (release): from all de novos on all chromosomes under the cross-fitted C11 rates (each chromosome scored by the
fold fit that did not see it), so a single table for the genome.
Rows of chrN.parquet: all feat11 rows (possible SNVs after the site filters), pos, alt_g (A0 C1 G2 T3), outcome (0 unobserved,
1 singleton, 2 AC >= 2), dbin, then m (expected latent mutations) and phat (P(singleton | observed)) for ho (offsets of the fold
that trained the C11 fit applied here, i.e. held out) and rel (release offsets). C11 layer A/B and theta from C11_f{1 - chrom % 2}.
Observed rows: phat without offsets is checked against the export_q32 file of the model (phat_c11 / phat_c11nx), and for C11
phat_ho against export_q32 phat_c11dn_fine. m is not renormalised after the offsets (N1 rows are untouched),
so genome-wide sums of m differ slightly from C11's.
"""
import json
import os
import sys

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

D = os.path.dirname(os.path.abspath(__file__))
os.chdir(D)
K = 20
MODEL = sys.argv[2] if len(sys.argv) > 2 else "C11"
CELLS, EC, OUT, EXP, BASE = {"C11": ("work/q32", "E0", "work/v1fine", "work/export_q32", "phat_c11"),
                             "C11dn": ("work/q32_c11dn/q32", "E3", "work/v1fine_c11dn", "work/q32_c11dn/export_q32", "phat_c11nx")}[MODEL]
os.makedirs(OUT, exist_ok=True)
dbin, sub6 = pl.col("dbin"), pl.col("sub6")
cls7 = pl.when(pl.col("tcls") == 0).then(6).otherwise(sub6).cast(pl.Int8)

if sys.argv[1] == "offsets":
    C = pl.concat([pl.read_parquet(f"{CELLS}/cells_chr{c}.parquet") for c in range(1, 23)]).group_by(
        "fold", "dbin", "sub6", "tcls", "t").agg(pl.all().sum())
    C = C.with_columns((pl.col(EC) / pl.col(EC).sum().over("fold", "t") * pl.col("O").sum().over("fold", "t")).alias("Es"),
                       cls7.alias("cls7")).filter(dbin.is_between(1, 5))
    tr = C.filter(pl.col("fold") == pl.col("t")).group_by(pl.col("t").cast(pl.Int8).alias("set"), "dbin", "cls7")
    ho = C.filter(pl.col("fold") != pl.col("t")).group_by(pl.lit(2, pl.Int8).alias("set"), "dbin", "cls7")
    o = pl.concat([g.agg(pl.col("O").sum(), pl.col("Es").sum()) for g in (tr, ho)]).sort("set", "dbin", "cls7")
    o = o.with_columns(((pl.col("O") + K) / (pl.col("Es") + K)).log().alias("off"))
    o.write_csv(f"{OUT}/offsets.tsv", separator="\t")
    print(o.filter(pl.col("set") == 2))
    sys.exit()

import build_featr
import features_x
import score_imaps
from build_sites import read_chrom

chrom = int(sys.argv[1])
c = f"chr{chrom}"
held = chrom % 2
t = 1 - held
EDGES = [10, 50, 200, 500, 1000, 5000]
par = json.load(open(f"work/fit/{MODEL}_f{t}/params.json"))
assert (par["train"]["col"], par["train"]["val"]) == ("fold", t)
th_all = np.exp(np.clip(np.log(np.asarray(par["theta"])), -12, 6))
tc = par["spec"]["theta_class"]
offs = pl.read_csv(f"{OUT}/offsets.tsv", separator="\t", schema_overrides={"set": pl.Int8, "dbin": pl.Int8, "cls7": pl.Int8})
assert offs.group_by("set").len().sort("set").rows() == [(0, 35), (1, 35), (2, 35)]
otab = {}
for s, nm in ((t, "ho"), (2, "rel"), (-1, "base")):
    a = np.zeros((9, 7))
    for r in offs.filter(pl.col("set") == s).iter_rows(named=True):
        a[r["dbin"], r["cls7"]] = r["off"]
    otab[nm] = a

fp = f"work/feat11/{c}.parquet"
pf = pq.ParquetFile(fp)
need = sorted(set(par["A"]) | set(par["B"]) | {tc, "tcls", "gstate"})
xcols = sorted(set(need) - set(pf.schema_arrow.names))
cols = sorted((set(need) - set(xcols)) | {"pos", "sub6", "ctx7", "outcome"})
side = features_x.AlignedSide(features_x.side_path(fp), xcols, 5_000_000)
L = int(pq.read_table(fp, columns=["pos"])["pos"].to_numpy().max()) + 2000
_, _, st, en, _, _ = build_featr.gene_maps(c, L)
seq = read_chrom(c)
ex = pl.read_parquet(f"{EXP}/{c}.parquet", columns=["pos", "alt_g", BASE] + (["phat_c11dn_fine"] if MODEL == "C11" else []))


def lin(df, w, b):
    out = np.full(df.height, b)
    for f, v in w.items():
        out += np.asarray(v)[df[f].to_numpy().astype(np.int64)]
    return out


tmp = f"{OUT}/{c}.parquet.tmp"
wr, obs, n = None, [], 0
for batch in pf.iter_batches(batch_size=5_000_000, columns=cols):
    df = features_x.attach(pl.from_arrow(batch), side.take(batch.num_rows), xcols)
    p = df["pos"].to_numpy().astype(np.int64)
    dist = build_featr.exon_dist(p, st, en)
    gene = df["gstate"].to_numpy() > 0
    db = np.where(~gene, 0, np.where(dist == 0, 1, 2 + np.searchsorted(EDGES, dist, side="left"))).astype(np.int8)
    k7 = np.where(df["tcls"].to_numpy() == 0, 6, df["sub6"].to_numpy()).astype(np.int64)
    ea = lin(df, par["A"], par["a0"])
    eb = np.clip(lin(df, par["B"], par["b0"]), -20, 20)
    th = th_all[df[tc].to_numpy().astype(np.int64)]
    _, alt = score_imaps.unfold(df, seq)
    out = {"pos": pa.array(p.astype(np.int32)), "alt_g": pa.array(alt.astype(np.int8)),
           "outcome": pa.array(df["outcome"].to_numpy().astype(np.int8)), "dbin": pa.array(db)}
    k = df["outcome"].to_numpy() > 0
    for nm, a in otab.items():
        if nm == "base":
            ea, eb, th, db, k7 = ea[k], eb[k], th[k], db[k], k7[k]
        e = np.clip(ea + a[db, k7], -30, 15)
        m = np.exp(e)
        l1p = np.log1p(m * th)
        ph = np.exp(-np.logaddexp(0, -eb) + e - (1 / th + 1) * l1p) / -np.expm1(-l1p / th)
        assert np.isfinite(ph).all()
        if nm == "base":
            base = ph
            continue
        out[f"m_{nm}"] = pa.array(m.astype(np.float32))
        out[f"phat_{nm}"] = pa.array(ph.astype(np.float32))
    tb = pa.table(out)
    if wr is None:
        wr = pq.ParquetWriter(tmp, tb.schema, compression="zstd")
    wr.write_table(tb)
    obs.append(pl.DataFrame({"pos": p[k].astype(np.int32), "alt_g": alt[k].astype(np.int8), "phat_ho": out["phat_ho"].to_numpy()[k],
                             "phat_rel": out["phat_rel"].to_numpy()[k], "base": base}))
    n += df.height
side.finish()
wr.close()
assert n == pf.metadata.num_rows
o = pl.concat(obs)
assert o.height == ex.height and (o["pos"] == ex["pos"]).all() and (o["alt_g"] == ex["alt_g"]).all(), c
d = float((o["base"] - ex[BASE]).abs().max())
assert d < 1e-5, d
if MODEL == "C11":
    d2 = float((o["phat_ho"] - ex["phat_c11dn_fine"]).abs().max())
    assert d2 < 1e-5, d2
o.drop("base").write_parquet(f"{OUT}/obs_{c}.parquet")
os.replace(tmp, f"{OUT}/{c}.parquet")
print(c, MODEL, n, "rows,", o.height, "observed; max |phat without offsets -", BASE, "|", d, flush=True)
