#!/usr/bin/env python3
"""SSC exome-listed de novo SNVs added back to the de novo set.
denovo-db lists SNVs found by the SSC exome studies (Iossifov, Krumm) only under those studies, even in children whose genome rows
are in our set. This lifts those SNVs (exome rows of children with genome rows, autosomal SNVs) to hg38 as prep_tracks.dnm
(single-hit same-chromosome liftover, alleles complemented on a minus-strand hit), checks the ref base against GRCh38 and drops sites
already in data/tracks/dnm.parquet for the same child.
  dnm_ssc_exome_addback.py rows      work/q53/dnm_addback.parquet (dnm.parquet columns; study = 'SSC exome add-back') and
                           work/q53/addback_sites.parquet (+ alt_g, fold, ri = row index in feat11 / feat11ss / featr / v1fine, dbin, sub6, tcls of the matching row)
  dnm_ssc_exome_addback.py track     data/tracks/dnm.parquet += work/q53/dnm_addback.parquet (backup of the old file kept)
  dnm_ssc_exome_addback.py offsets   V1 offsets with the add-back (work/q53/v1fine_offsets.tsv, same method as dnm_offsets.py offsets)
                           and the change against work/v1fine/offsets.tsv"""
import gzip
import os
import shutil
import sys

import numpy as np
import polars as pl

os.chdir(os.path.dirname(os.path.abspath(__file__)))
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
os.makedirs("work/q53", exist_ok=True)

if sys.argv[1] == "rows":
    from pyliftover import LiftOver
    from build_sites import read_chrom
    F = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/data/dl_ssc/denovo-db.ssc-samples.variants.tsv.gz"
    lines = [l for l in gzip.open(F, "rt") if not l.startswith("##")]
    df = pl.read_csv("".join(lines).encode(), separator="\t", infer_schema_length=0).rename({"#SampleID": "s"})
    df = df.filter(pl.col("Variant").str.contains(r"^[ACGT]>[ACGT]$"), pl.col("Chr").is_in([str(i) for i in range(1, 23)]))
    k = ["s", "Chr", "Position", "Variant"]
    g = df.filter(pl.col("SequenceType") == "genome").unique(k)
    e = df.filter((pl.col("SequenceType") == "exome") & pl.col("s").is_in(g["s"].unique().to_list())).unique(k)
    lo = LiftOver("/g/data/jb96/software/liftover/hg19ToHg38.over.chain.gz")
    comp = str.maketrans("ACGT", "TGCA")
    rows = []
    for r in e.iter_rows(named=True):
        hit = lo.convert_coordinate("chr" + r["Chr"], int(r["Position"]) - 1)
        if hit and len(hit) == 1 and hit[0][0] == "chr" + r["Chr"]:
            ref, alt = r["Variant"].split(">")
            if hit[0][2] == "-":
                ref, alt = ref.translate(comp), alt.translate(comp)
            rows.append((int(r["Chr"]), hit[0][1] + 1, ref, alt, "SSC exome add-back", r["s"]))
    a = pl.DataFrame(rows, schema=["chrom", "pos", "ref", "alt", "study", "sample"], orient="row").with_columns(
        pl.col("chrom").cast(pl.Int8), pl.col("pos").cast(pl.Int32))
    n0 = a.height
    bad = 0
    keep = []
    for c in range(1, 23):
        x = a.filter(pl.col("chrom") == c)
        if not x.height:
            continue
        seq = read_chrom(f"chr{c}")
        g38 = np.array(list("ACGTN"))[np.minimum(seq[x["pos"].to_numpy() - 1].astype(np.int64), 4)]
        ok = g38 == x["ref"].to_numpy()
        bad += int((~ok).sum())
        keep.append(x.filter(pl.Series(ok)))
    a = pl.concat(keep)
    d = pl.read_parquet("data/tracks/dnm.parquet")
    dup = a.join(d, on=["chrom", "pos", "sample"], how="semi").height
    a = a.join(d, on=["chrom", "pos", "sample"], how="anti")
    print("exome SNVs", e.height, "lifted", n0, "ref mismatch", bad, "already in dnm.parquet", dup, "kept", a.height)
    a.write_parquet("work/q53/dnm_addback.parquet")
    a = a.with_columns(pl.col("alt").replace_strict(CODE).cast(pl.Int8).alias("alt_g"))
    parts = []
    for c in range(1, 23):
        x = a.filter(pl.col("chrom") == c)
        if not x.height:
            continue
        ps = x["pos"].unique().implode()
        v = pl.scan_parquet(f"work/v1fine/chr{c}.parquet").with_row_index("ri").filter(pl.col("pos").is_in(ps)).select(
            "ri", "pos", "alt_g", "dbin").collect()
        f = pl.scan_parquet(f"work/feat11/chr{c}.parquet").with_row_index("ri").filter(pl.col("pos").is_in(ps)).select(
            "ri", "pos", "sub6", "tcls").collect()
        assert (v["ri"] == f["ri"]).all() and (v["pos"] == f["pos"]).all()
        parts.append(x.join(v.hstack(f.select("sub6", "tcls")), on=["pos", "alt_g"], how="left"))
    s = pl.concat(parts).with_columns((pl.col("chrom") % 2).cast(pl.Int8).alias("fold"))
    print("sites without a feat11 row", s["dbin"].null_count())
    print(s.group_by("dbin").len().sort("dbin"))
    s.write_parquet("work/q53/addback_sites.parquet")
    sys.exit()

if sys.argv[1] == "track":
    old = "data/tracks/dnm_pre_q53.parquet"
    assert not os.path.exists(old)
    d = pl.read_parquet("data/tracks/dnm.parquet")
    a = pl.read_parquet("work/q53/dnm_addback.parquet").select(d.columns)
    shutil.copy2("data/tracks/dnm.parquet", old)
    n = pl.concat([d, a.cast(d.schema)])
    assert n.unique(["chrom", "pos", "alt", "sample"]).height == d.unique(["chrom", "pos", "alt", "sample"]).height + a.height  # d has 1 duplicate row (Turner_2017 13258.p1 chr9:40931386), kept
    n.write_parquet("data/tracks/dnm.parquet.tmp")
    os.replace("data/tracks/dnm.parquet.tmp", "data/tracks/dnm.parquet")
    print("dnm track", d.height, "->", n.height)
    sys.exit()

K = 20
s = pl.read_parquet("work/q53/addback_sites.parquet").drop_nulls("dbin")
C = pl.concat([pl.read_parquet(f"work/q32/cells_chr{c}.parquet") for c in range(1, 23)]).group_by(
    "fold", "dbin", "sub6", "tcls", "t").agg(pl.all().sum())
add = s.group_by("fold", "dbin", pl.col("sub6").cast(pl.Int16), pl.col("tcls").cast(pl.Int16)).len("A")
C2 = C.join(add, on=["fold", "dbin", "sub6", "tcls"], how="left").fill_null(0).with_columns((pl.col("O") + pl.col("A")).alias("O"))
assert C2["A"].sum() == 2 * add["A"].sum()
cls7 = pl.when(pl.col("tcls") == 0).then(6).otherwise(pl.col("sub6")).cast(pl.Int8)


def offs(C):
    C = C.with_columns((pl.col("E0") / pl.col("E0").sum().over("fold", "t") * pl.col("O").sum().over("fold", "t")).alias("Es"),
                       cls7.alias("cls7")).filter(pl.col("dbin").is_between(1, 5))
    tr = C.filter(pl.col("fold") == pl.col("t")).group_by(pl.col("t").cast(pl.Int8).alias("set"), "dbin", "cls7")
    ho = C.filter(pl.col("fold") != pl.col("t")).group_by(pl.lit(2, pl.Int8).alias("set"), "dbin", "cls7")
    o = pl.concat([g.agg(pl.col("O").sum(), pl.col("Es").sum()) for g in (tr, ho)]).sort("set", "dbin", "cls7")
    return o.with_columns(((pl.col("O") + K) / (pl.col("Es") + K)).log().alias("off"))


old = pl.read_csv("work/v1fine/offsets.tsv", separator="\t", schema_overrides={"set": pl.Int8, "dbin": pl.Int8, "cls7": pl.Int8})
o0 = offs(C)
chk = o0.join(old, on=["set", "dbin", "cls7"])
assert chk.height == 105 and (chk["off"] - chk["off_right"]).abs().max() < 1e-9, "q32 cells do not reproduce work/v1fine/offsets.tsv"
o1 = offs(C2)
o1.write_csv("work/q53/v1fine_offsets.tsv", separator="\t")
d = o1.join(old.select("set", "dbin", "cls7", pl.col("O").alias("O_old"), pl.col("off").alias("off_old")), on=["set", "dbin", "cls7"]).with_columns(
    (pl.col("off") - pl.col("off_old")).alias("d"))
with pl.Config(tbl_rows=120, float_precision=4):
    print(d.filter(pl.col("set") == 2).select("dbin", "cls7", "O_old", "O", "off_old", "off", "d"))
    print(d.group_by("set", "dbin").agg(pl.col("O_old").sum(), pl.col("O").sum(), pl.col("d").abs().max().alias("max_abs_d"),
                                         (pl.col("d") * pl.col("Es")).sum() / pl.col("Es").sum()).sort("set", "dbin"))
