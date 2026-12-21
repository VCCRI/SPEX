#!/usr/bin/env python3
"""CDS de novo O/E per study (SSC split into probands and siblings) for the given models, held out, folds pooled.
Writes notes/dnm_study_oe.tsv.
  dnm_study_oe.py MODEL [MODEL ...]"""
import os
import sys

import polars as pl

os.chdir(os.path.dirname(os.path.abspath(__file__)))
d = pl.read_parquet("data/tracks/dnm.parquet").with_columns(pl.col("sample").str.extract(r"\.([ps])\d$").alias("role"))
d = d.with_columns(pl.when(pl.col("role") == "p").then(pl.lit("SSC probands")).when(pl.col("role") == "s").then(pl.lit("SSC siblings"))
                   .otherwise(pl.col("study")).alias("group"))
pos = []
for c in range(1, 23):
    mm = pl.read_parquet(f"work/featr/dnsample_chr{c}.parquet", columns=["pos", "dnm"])
    s = pl.read_parquet(f"work/featr_x/dnsample_chr{c}.parquet", columns=["pos", "reg10"])
    pos.append(mm.hstack(s.select("reg10")).filter(pl.col("dnm") > 0).select("pos", "reg10").unique("pos")
               .with_columns(pl.lit(c, pl.Int8).alias("chrom")))
j = d.join(pl.concat(pos), on=["chrom", "pos"]).with_columns((pl.col("chrom") % 2).alias("fold"))
O = j.filter(pl.col("reg10") == 1).group_by("group", "fold").len("O")
TOT = j.group_by("group", "fold").len("TO")
rows = []
for m in sys.argv[1:]:
    sh = pl.read_parquet(f"work/eval_r/{m}/dnm_cells.parquet").filter((pl.col("spec") == "reg10") & (pl.col("key").cast(pl.Utf8) == "1")).select("fold", "share")
    e = TOT.join(sh, on="fold").with_columns((pl.col("TO") * pl.col("share")).alias("Es")).join(O, on=["group", "fold"], how="left").fill_null(0)
    rows.append(e.group_by("group").agg(pl.col("O").sum(), pl.col("Es").sum()).with_columns(
        (pl.col("O") / pl.col("Es")).alias("oe"), (pl.col("O").sqrt() / pl.col("Es")).alias("se"), pl.lit(m).alias("model")))
t = pl.concat(rows).filter(pl.col("O") >= 20).sort("model", "O", descending=[False, True])
t.write_csv(os.environ.get("DNM_STUDY_OUT", "notes/dnm_study_oe.tsv"), separator="\t")
with pl.Config(tbl_rows=60, float_precision=3):
    print(t.select("model", "group", "O", "oe", "se"))
