#!/usr/bin/env python3
"""Track prep: regional tracks and de novo SNVs onto GRCh38.

Regional tracks go onto a GRCh38 10-kb grid (bin = pos // 10000): each source value is sampled at 10-kb steps in its own
build, the sample point is lifted with pyliftover, and values landing in the same GRCh38 bin are averaged.
Outputs (data/tracks/):
  regional_10kb.parquet  chrom (int8), bin (int32), recomb_sexavg, recomb_male, recomb_female (Kong 2010, Build 36,
                         standardized rate), rt (UW Repli-seq GM12878 wavelet signal, hg19; higher = earlier), bval (Murphy 2023
                         CADD_bestfit B, hg19, 0-1000)
  dnm.parquet            chrom, pos (GRCh38, 1-based), ref, alt (forward strand), study, sample; genome-sequenced studies only,
                         SNVs only, one row per sample x site
  prep_tracks.json       counts lifted / unlifted per source
"""
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np
import polars as pl
import pyBigWig
from pyliftover import LiftOver

D = os.path.dirname(os.path.abspath(__file__))
DL = os.path.join(D, "data", "dl")
OUT = os.path.join(D, "data", "tracks")
CHAIN_HG18 = os.path.join(DL, "hg18ToHg38.over.chain.gz")
CHAIN_HG19 = "/g/data/jb96/software/liftover/hg19ToHg38.over.chain.gz"
KONG = os.path.join(DL, "decode", "addendum")
RT_BW = os.path.join(DL, "wgEncodeUwRepliSeqGm12878WaveSignalRep1.bigWig")
BMAP = "/g/data/jb96/steve/CAPS_extensions_2026/labelled_sets/data/bmaps/CADD_bestfit"
DNDB = ["/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/data/denovo-db.non-ssc.tsv.gz",
        "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/data/dl_ssc/denovo-db.ssc-samples.variants.tsv.gz"]
AUTO = [f"chr{i}" for i in range(1, 23)]
STEP = 10_000
stats = {}


def lift_points(lo, chrom, positions):
    """positions 0-based in source build -> list of (hg38 chrom, 0-based pos) or None. Same-chromosome hits only."""
    out = []
    for p in positions:
        r = lo.convert_coordinate(chrom, int(p))
        out.append((r[0][0], r[0][1]) if r and len(r) == 1 and r[0][0] == chrom else None)
    return out


def accumulate(acc, name, lifted, values):
    for hit, v in zip(lifted, values):
        if hit is None or v is None or not np.isfinite(v):
            continue
        c, p = hit
        acc[(int(c[3:]), p // STEP)][name].append(float(v))


def kong(acc):
    lo = LiftOver(CHAIN_HG18)
    for sex in ("sex-averaged", "male", "female"):
        name = {"sex-averaged": "recomb_sexavg", "male": "recomb_male", "female": "recomb_female"}[sex]
        df = pl.read_csv(os.path.join(KONG, f"{sex}.rmap"), separator="\t", schema_overrides={"stdrate": pl.Float64})
        df = df.filter(pl.col("chr").is_in(AUTO))
        n = nl = 0
        for (c,), g in df.group_by("chr"):
            lifted = lift_points(lo, c, (g["pos"] - 1).to_list())  # pos = 10-kb bin midpoint, 1-based
            accumulate(acc, name, lifted, g["stdrate"].to_list())
            n += len(lifted)
            nl += sum(h is not None for h in lifted)
        stats[name] = {"bins": n, "lifted": nl}


def rt(acc):
    lo = LiftOver(CHAIN_HG19)
    bw = pyBigWig.open(RT_BW)
    n = nl = 0
    for c in AUTO:
        L = bw.chroms().get(c)
        if not L:
            continue
        starts = np.arange(0, L - STEP, STEP)
        vals = bw.stats(c, 0, int(starts[-1] + STEP), nBins=len(starts), type="mean")
        lifted = lift_points(lo, c, starts + STEP // 2)
        accumulate(acc, "rt", lifted, vals)
        n += len(lifted)
        nl += sum(h is not None for h in lifted)
    stats["rt"] = {"bins": n, "lifted": nl}


def bmap(acc):
    lo = LiftOver(CHAIN_HG19)
    n = nl = 0
    for c in AUTO:
        f = os.path.join(BMAP, f"{c}.bmap.txt")
        if not os.path.exists(f):
            sys.exit(f"missing {f}")
        seg = np.loadtxt(f, dtype=np.int64)
        ends = np.cumsum(seg[:, 1])
        starts = np.arange(0, ends[-1] - STEP, STEP)
        mids = starts + STEP // 2
        b = seg[np.searchsorted(ends, mids, side="right"), 0]
        lifted = lift_points(lo, c, mids)
        accumulate(acc, "bval", lifted, b.astype(float))
        n += len(lifted)
        nl += sum(h is not None for h in lifted)
    stats["bval"] = {"bins": n, "lifted": nl}


def dnm():
    lo = LiftOver(CHAIN_HG19)
    frames = []
    for f in DNDB:
        with gzip.open(f, "rt") as fh:
            lines = [l for l in fh if not l.startswith("##")]
        df = pl.read_csv("".join(lines).encode(), separator="\t", infer_schema_length=0)
        df = df.rename({df.columns[0]: "SampleID"})
        frames.append(df.select("SampleID", "StudyName", "SequenceType", "Chr", "Position", "Variant"))
    df = pl.concat(frames).filter(pl.col("SequenceType") == "genome")
    n0 = df.height
    df = df.with_columns(pl.col("Variant").str.extract(r"^([ACGT])>([ACGT])$", 1).alias("ref"),
                         pl.col("Variant").str.extract(r"^([ACGT])>([ACGT])$", 2).alias("alt"))
    df = df.drop_nulls(["ref", "alt"]).unique(["SampleID", "Chr", "Position", "Variant"])
    n_snv = df.height
    df = df.with_columns(pl.when(pl.col("Chr").str.starts_with("chr")).then(pl.col("Chr"))
                         .otherwise("chr" + pl.col("Chr")).alias("c")).filter(pl.col("c").is_in(AUTO))
    rows = []
    for r in df.iter_rows(named=True):
        hit = lo.convert_coordinate(r["c"], int(r["Position"]) - 1)
        if hit and len(hit) == 1 and hit[0][0] == r["c"]:
            # strand flip on liftover: complement alleles
            ref, alt = r["ref"], r["alt"]
            if hit[0][2] == "-":
                comp = str.maketrans("ACGT", "TGCA")
                ref, alt = ref.translate(comp), alt.translate(comp)
            rows.append((int(r["c"][3:]), hit[0][1] + 1, ref, alt, r["StudyName"], r["SampleID"]))
    out = pl.DataFrame(rows, schema=["chrom", "pos", "ref", "alt", "study", "sample"], orient="row")
    out = out.with_columns(pl.col("chrom").cast(pl.Int8), pl.col("pos").cast(pl.Int32))
    stats["dnm"] = {"genome_rows": n0, "snv_unique": n_snv, "autosomal_lifted": out.height,
                    "by_study": dict(out.group_by("study").len().iter_rows())}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    acc = defaultdict(lambda: defaultdict(list))
    kong(acc)
    rt(acc)
    bmap(acc)
    cols = ["recomb_sexavg", "recomb_male", "recomb_female", "rt", "bval"]
    rows = [(c, b, *[float(np.mean(v[k])) if v.get(k) else None for k in cols]) for (c, b), v in acc.items()]
    reg = pl.DataFrame(rows, schema=["chrom", "bin"] + cols, orient="row").with_columns(
        pl.col("chrom").cast(pl.Int8), pl.col("bin").cast(pl.Int32)).sort("chrom", "bin")
    reg.write_parquet(os.path.join(OUT, "regional_10kb.parquet"))
    stats["regional_bins"] = reg.height
    d = dnm()
    d.write_parquet(os.path.join(OUT, "dnm.parquet"))
    with open(os.path.join(OUT, "prep_tracks.json"), "w") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
