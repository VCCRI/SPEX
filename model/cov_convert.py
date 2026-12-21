#!/usr/bin/env python3
"""gnomAD v3.0.1 genome coverage summary (81 GB tsv.bgz, one row per base) -> per-chromosome arrays.
Output data/cov/chr{N}.npz with
  med   uint8  median_approx depth, capped at 255 (0 where the file has no row)
  o10   uint8  percent of samples with depth > 10 (over_10 x 100, rounded; 0 where no row)
Autosomes only. Positions are 1-based in the file; array index = pos - 1.
"""
import os
import sys
import time

import numpy as np
import polars as pl

SRC = "/scratch/jb96/sm3212/mutability_design/gnomad.genomes.r3.0.1.coverage.summary.tsv.bgz"
D = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(D, "data", "cov")
FAI = "/g/data/jb96/References_and_Databases/Homo_sapiens_assembly38.fasta/Homo_sapiens_assembly38.fasta.fai"


def main():
    """Streams `zcat` (handles multi-member bgzip) through pyarrow's incremental CSV reader: constant memory."""
    import subprocess
    import pyarrow as pa
    import pyarrow.csv as pacsv
    os.makedirs(OUT, exist_ok=True)
    lens = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(FAI)}
    arrays = {f"chr{i}": (np.zeros(lens[f"chr{i}"], np.uint8), np.zeros(lens[f"chr{i}"], np.uint8)) for i in range(1, 23)}
    seen = {k: 0 for k in arrays}
    t0 = time.time()
    proc = subprocess.Popen(["zcat", SRC], stdout=subprocess.PIPE, bufsize=1 << 24)
    reader = pacsv.open_csv(
        proc.stdout,
        read_options=pacsv.ReadOptions(block_size=1 << 26),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(include_columns=["locus", "median_approx", "over_10"],
                                             column_types={"locus": pa.string(), "median_approx": pa.float64(),
                                                           "over_10": pa.float64()},
                                             null_values=["NA", "", "nan"]))
    nb = 0
    try:
      for batch in reader:
        b = pl.from_arrow(batch)
        b = b.with_columns(pl.col("locus").str.split_exact(":", 1).struct.rename_fields(["c", "p"]).alias("_l")).unnest("_l")
        b = b.filter(pl.col("c").is_in(list(arrays)))
        for (c,), g in b.group_by("c"):
            pos = g["p"].cast(pl.Int64).to_numpy() - 1
            if pos.min() < 0:
                sys.exit(f"position 0 in coverage file on {c}")
            med, o10 = arrays[c]
            med[pos] = np.clip(np.nan_to_num(g["median_approx"].to_numpy()), 0, 255).astype(np.uint8)
            o10[pos] = np.round(np.nan_to_num(g["over_10"].to_numpy()) * 100).astype(np.uint8)
            seen[c] += len(pos)
        nb += 1
        if nb % 200 == 0:
            print(f"{time.time() - t0:.0f}s batches {nb} rows {sum(seen.values()):,}", flush=True)
    finally:
        if proc.poll() is None and sys.exc_info()[0] is not None:
            proc.kill()
    rc = proc.wait()
    if rc != 0:
        sys.exit(f"zcat exited {rc}")
    # completeness: acrocentric chromosomes are only ~77-86% ACGT, so require >= 70% of the length (a truncated stream fails this)
    short = {c: (seen[c], len(arrays[c][0])) for c in arrays if seen[c] < 0.7 * len(arrays[c][0])}
    print("rows per chromosome:", {c: seen[c] for c in arrays}, flush=True)
    if short:
        sys.exit(f"coverage rows missing for: {short}")
    for c, (med, o10) in arrays.items():
        tmp = os.path.join(OUT, f"{c}.tmp.npz")
        np.savez(tmp, med=med, o10=o10)
        os.replace(tmp, os.path.join(OUT, f"{c}.npz"))
        print(c, "rows", seen[c], "len", len(med), "o10>=80", int((o10 >= 80).sum()), flush=True)


if __name__ == "__main__":
    main()
