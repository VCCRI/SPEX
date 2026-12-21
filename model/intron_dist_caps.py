#!/usr/bin/env python3
"""Held-out CAPS under V1 fine (phat_v1) and C11 (phat_c11) for intronic SNVs (cls 5) by distance to the nearest exon
(merged GENCODE v49 exons of all transcripts, build_featr.exon_dist), outside N1, with N1 deep intronic and N1 intergenic beside them;
all rows and ie == 2; binomial SE and 1-Mb block SE. Up to 200 bp also split by side: donor (the nearest exon is upstream on the
transcript strand) or acceptor, from the strands of transcripts spanning the site (both strands or none -> "ambiguous").
Writes notes/paper_pack_V1_intron_dist.tsv.
"""
import gzip
import os
import re

import numpy as np
import polars as pl

import build_featr

os.chdir(os.path.dirname(os.path.abspath(__file__)))
EDGES = [2, 10, 20, 50, 100, 200, 500, 1000]
LAB = ["0 (exonic in another transcript)", "1-2", "3-10", "11-20", "21-50", "51-100", "101-200", "201-500", "501-1000", ">1000"]
M = {"V1": "phat_v1", "C11": "phat_c11"}

parts = []
for c in range(1, 23):
    e = pl.read_parquet(f"work/export_v1/chr{c}.parquet", columns=["pos", "alt_g", "cls", "n1", "ie", "single", "block", "phat_v1"])
    q = pl.read_parquet(f"work/export_q31/chr{c}.parquet", columns=["pos", "alt_g", "phat_c11"])
    assert e.height == q.height and (e["pos"] == q["pos"]).all() and (e["alt_g"] == q["alt_g"]).all(), c
    assert all(x[v].null_count() == 0 and x[v].is_nan().sum() == 0 for x, v in ((e, "phat_v1"), (q, "phat_c11"))), c
    L = int(e["pos"].max()) + 2000
    e = e.with_columns(q["phat_c11"]).filter(pl.col("cls").is_in([0, 5]))
    _, _, st, en, _, _ = build_featr.gene_maps(f"chr{c}", L)
    plus, minus = np.zeros(L + 2, np.int32), np.zeros(L + 2, np.int32)
    with gzip.open(build_featr.GTF, "rt") as fh:
        for line in fh:
            if not line.startswith(f"chr{c}\t"):
                continue
            f = line.split("\t", 8)
            if f[2] != "transcript":
                continue
            a, b = int(f[3]), min(int(f[4]), L)
            if a > L:
                continue
            (plus if f[6] == "+" else minus)[a] += 1
            (plus if f[6] == "+" else minus)[b + 1] -= 1
    plus, minus = np.cumsum(plus) > 0, np.cumsum(minus) > 0
    p = e["pos"].to_numpy().astype(np.int64)
    i = np.searchsorted(st, p, side="right")
    prev_end = np.where(i > 0, en[np.maximum(i - 1, 0)], -10**12)
    next_st = np.where(i < len(st), st[np.minimum(i, len(st) - 1)], 10**12)
    dist = build_featr.exon_dist(p, st, en)
    up = (p - prev_end) <= (next_st - p)   # nearest exon lies at lower coordinates (ties go upstream)
    side = np.select([plus[p] & ~minus[p] & up, plus[p] & ~minus[p] & ~up, minus[p] & ~plus[p] & ~up, minus[p] & ~plus[p] & up],
                     ["donor", "acceptor", "donor", "acceptor"], "ambiguous")
    dbin = np.where(dist == 0, 0, 1 + np.searchsorted(EDGES, dist, side="left"))
    e = e.with_columns(pl.Series("dbin", dbin.astype(np.int8)), pl.Series("side", side), pl.lit(c).alias("chrom"))
    parts.append(e.group_by("cls", "n1", "ie", "dbin", "side", "chrom", "block").agg(
        pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
        *[pl.col(v).cast(pl.Float64).sum().alias(f"E_{m}") for m, v in M.items()],
        *[(pl.col(v).cast(pl.Float64) * (1 - pl.col(v).cast(pl.Float64))).sum().alias(f"W_{m}") for m, v in M.items()]))
    print("chr", c, e.height, flush=True)
d = pl.concat(parts)

intr, n1 = (pl.col("cls") == 5), pl.col("n1") == 1
G = {}
for b, lab in enumerate(LAB):
    G[f"intronic non-N1, {lab} bp"] = intr & ~n1 & (pl.col("dbin") == b)
    if 1 <= b <= 6:
        for s in ("donor", "acceptor", "ambiguous"):
            G[f"intronic non-N1, {lab} bp, {s}"] = intr & ~n1 & (pl.col("dbin") == b) & (pl.col("side") == s)
G["intronic non-N1, > 50 bp"] = intr & ~n1 & (pl.col("dbin") >= 5)
G["intronic non-N1, > 200 bp"] = intr & ~n1 & (pl.col("dbin") >= 7)
G["intronic N1 (deep intronic)"] = intr & n1
G["intergenic N1"] = (pl.col("cls") == 0) & n1
G["intergenic non-N1"] = (pl.col("cls") == 0) & ~n1

rows = []
for rset, rf in (("all", pl.lit(True)), ("pass", pl.col("ie") == 2)):
    for g, f in G.items():
        s = d.filter(f & rf)
        for m in M:
            b = s.group_by("chrom", "block").agg(pl.col("n").sum(), pl.col("O").sum(), pl.col(f"E_{m}").sum(), pl.col(f"W_{m}").sum())
            n = int(b["n"].sum())
            caps = float((b["O"].sum() - b[f"E_{m}"].sum()) / n) if n else float("nan")
            u = ((b["O"] - b[f"E_{m}"]).to_numpy() - b["n"].to_numpy() * caps) / n if n else np.zeros(0)
            k = len(u)
            rows.append({"group": g, "rows": rset, "model": m, "n": n, "caps": caps,
                         "se_binom": float(np.sqrt(b[f"W_{m}"].sum()) / n) if n else float("nan"),
                         "se_block": float(np.sqrt(k / (k - 1) * (u ** 2).sum())) if k > 1 else float("nan"), "blocks": k})
t = pl.DataFrame(rows)
t.write_csv("notes/paper_pack_V1_intron_dist.tsv", separator="\t")
with pl.Config(tbl_rows=200, tbl_cols=10, fmt_str_lengths=60, float_precision=5):
    print(t.filter(pl.col("rows") == "pass"))
