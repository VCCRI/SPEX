#!/usr/bin/env python3
"""Fig. 4 three-model values : C11 (no offsets), V1 fine and
V4 = C11dn (C11 terms refitted jointly with the training fold's de novos), all held out by chromosome parity.
-> figures_paper/fig4_three_models.tsv (one row per model)

CAPS: every observed SNV of work/export_v1ss (all, and filter-passing ie == 2); phat of C11, V1 and V4 from work/q50/obs (export_q32
phat_c11, phat_c11dn_fine and q32_c11dn phat_c11nx with the refitted island levels) and work/v1ss/obs (V1ss = phat_ho). Canonical LoF as lof_split_caps.py (cls 3 with worst_csq
stop_gained / splice donor / acceptor). SE over 1-Mb blocks; differences use the paired block influence.
CDS de novo O/E: paper_pack.py section 4 method (held-out reg10 share of work/eval_r/<M>/dnm_cells x de novo total), control pool
as paper_pack (Jonsson2017, GONL, Conrad2011, Besenbacher2014, SSC siblings), a smaller pool (Jonsson2017, GONL, SSC siblings)
and all studies pooled.
Exonic de novo O/E (all cohorts, dbin 1 = inside a GENCODE exon): work/q32 cells as v1_export.py; given in the notes, not here.
"""
import numpy as np
import polars as pl

from build_sites import BASE

CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
M = {"C11": "phat_c11", "V1": "phat_v1", "V1ss": "phat_v1ss", "V4": "phat_v4"}
EVAL = {"C11": "C11", "V1": "V1", "V1ss": "V1ss", "V4": "C11dn"}
LOF = ["stop_gained", "splice_donor_variant", "splice_acceptor_variant"]
parts = []
for c in range(1, 23):
    e = pl.read_parquet(f"work/export_v1ss/chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "cls", "ie", "single", "block"])
    a = pl.read_parquet(f"work/q50/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_c11", "phat_v1", "phat_v4"])
    s = pl.read_parquet(f"work/v1ss/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_ho"])
    for x in (a, s):
        assert x.height == e.height and (x["pos"] == e["pos"]).all() and (x["alt_g"] == e["alt_g"]).all(), c
    e = e.with_columns(a["phat_c11"], a["phat_v1"], a["phat_v4"], s["phat_ho"].alias("phat_v1ss"))
    for v in M.values():
        assert e[v].null_count() == 0 and not e[v].is_nan().any(), (c, v)
    k = (pl.scan_parquet(BASE).select("locus", "alleles", "AC", "filters", "worst_csq")
         .filter(pl.col("locus").str.starts_with(f"chr{c}:") & (pl.col("AC") > 0) & (pl.col("filters") == "PASS"))
         .with_columns(pl.col("locus").str.split(":").list.get(1).cast(pl.Int32).alias("pos"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 1).replace_strict(CODE, default=None).cast(pl.Int8).alias("ref_g"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 2).replace_strict(CODE, default=None).cast(pl.Int8).alias("alt_g"))
         .drop_nulls(["ref_g", "alt_g"]).select("pos", "ref_g", "alt_g", "worst_csq").collect(engine="streaming"))
    l3 = e.filter(pl.col("cls") == 3).join(k, on=["pos", "ref_g", "alt_g"], how="left")
    assert l3.height == e.filter(pl.col("cls") == 3).height, c
    l3 = l3.filter(pl.col("worst_csq").is_in(LOF)).with_columns(pl.lit("lof").alias("g"))
    e = e.filter(pl.col("cls").is_in([1, 2])).with_columns(pl.when(pl.col("cls") == 1).then(pl.lit("syn")).otherwise(pl.lit("mis")).alias("g"))
    d = pl.concat([e, l3.select(e.columns)])
    for rs, sub in (("all", d), ("pass", d.filter(pl.col("ie") == 2))):
        parts.append(sub.group_by("g", "block").agg(pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
                                                    *[pl.col(v).cast(pl.Float64).sum().alias(f"E_{m}") for m, v in M.items()])
                     .with_columns(pl.lit(rs).alias("rows"), pl.lit(c, pl.Int8).alias("chrom")))
    print("chr", c, d.height, "canonical LoF", l3.height, flush=True)
g = pl.concat(parts)


def infl(sub, m):
    k = sub.group_by("chrom", "block").agg(pl.col("n").sum(), pl.col("O").sum(), pl.col(f"E_{m}").sum().alias("E"))
    n = k["n"].sum()
    dd = (k["O"] - k["E"]).to_numpy()
    b = dd.sum() / n
    return n, b, k.select("chrom", "block").with_columns(pl.Series("u", (dd - k["n"].to_numpy() * b) / n))


def se(u):
    return float(np.sqrt(len(u) / (len(u) - 1) * (u ** 2).sum()))


rows = {m: {"model": m} for m in M}
for rs in ("all", "pass"):
    for m in M:
        r = {k: infl(g.filter((pl.col("rows") == rs) & (pl.col("g") == k)), m) for k in ("syn", "mis", "lof")}
        rows[m][f"n_syn_{rs}"] = r["syn"][0]
        rows[m][f"syn_caps_{rs}"] = r["syn"][1]
        rows[m][f"syn_se_{rs}"] = se(r["syn"][2]["u"].to_numpy())
        for k in ("mis", "lof"):
            j = r[k][2].join(r["syn"][2], on=["chrom", "block"], how="full", coalesce=True).fill_null(0)
            rows[m][f"n_{k}_{rs}"] = r[k][0]
            rows[m][f"{k}_minus_syn_{rs}"] = r[k][1] - r["syn"][1]
            rows[m][f"{k}_minus_syn_se_{rs}"] = se((j["u"] - j["u_right"]).to_numpy())

CTRL = ["Jonsson2017", "GONL", "Conrad2011", "Besenbacher2014"]
d = pl.read_parquet("data/tracks/dnm.parquet").with_columns(pl.col("sample").str.extract(r"\.([ps])\d$").alias("role"))
pos = []
for c in range(1, 23):
    mm = pl.read_parquet(f"work/featr/dnsample_chr{c}.parquet", columns=["pos", "dnm"])
    s = pl.read_parquet(f"work/featr_x/dnsample_chr{c}.parquet", columns=["reg10"])
    pos.append(mm.hstack(s).filter(pl.col("dnm") > 0).select("pos", "reg10").unique("pos").with_columns(pl.lit(c, pl.Int8).alias("chrom")))
j = d.join(pl.concat(pos), on=["chrom", "pos"]).with_columns((pl.col("chrom") % 2).alias("fold"))
pools = {"ctrl_pack": pl.col("study").is_in(CTRL) | (pl.col("role") == "s"),
         "ctrl_req": pl.col("study").is_in(["Jonsson2017", "GONL"]) | (pl.col("role") == "s"), "all": pl.lit(True)}
for m in M:
    sh = pl.read_parquet(f"work/eval_r/{EVAL[m]}/dnm_cells.parquet").filter(pl.col("spec") == "reg10").select(
        "fold", pl.col("key").cast(pl.Int8).alias("reg10"), "share")
    for p, f in pools.items():
        x = j.filter(f)
        tot = x.group_by("fold").len("TO")
        es = tot.join(sh.filter(pl.col("reg10") == 1), on="fold").select((pl.col("TO") * pl.col("share")).sum()).item()
        o = x.filter(pl.col("reg10") == 1).height
        rows[m][f"cds_dnm_O_{p}"] = o
        rows[m][f"cds_dnm_oe_{p}"] = o / es
        rows[m][f"cds_dnm_se_{p}"] = np.sqrt(o) / es
t = pl.DataFrame(list(rows.values()))
t.write_csv("figures_paper/fig4_three_models.tsv", separator="\t")
with pl.Config(tbl_cols=-1, tbl_width_chars=400, float_precision=4):
    print(t.transpose(include_header=True, column_names="model"))
