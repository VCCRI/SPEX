#!/usr/bin/env python3
"""Calibration by bias size: per model x set x strata spec x fold, from work/eval/<model>/cells.parquet
(evaluate.py summary output). Bias d = (O - E) / n in singleton-proportion units (phat set) or P(observed) units (pvar set).

Cells used: n >= --min-n and >= --min-blocks 1-Mb blocks (as evaluate.py). Per spec x fold:
  rms_d       n-weighted root-mean-square d
  max_abs_d   largest |d| over cells
  max_sig_d   largest |d| over cells whose cluster |zc| > 3 (bias distinguishable from noise)
  frac_gt_T   share of the spec's sites in cells with |d| > T and |zc| > 3, for each tolerance T
Writes a markdown table (one row per model x spec, folds side by side) and a TSV with every number.

  calib_size.py --models C0,C1,C2,C3,C4,G2 [--eval work/eval] [--set phat] [--tol 0.005,0.01] [--out notes/calibration_size]
"""
import argparse
import os

import polars as pl


def summarise(cells, tols, min_n, min_blocks):
    c = cells.filter((pl.col("n") >= min_n) & (pl.col("G") >= min_blocks))
    sig = pl.col("zc").abs() > 3
    aggs = [((pl.col("n") * pl.col("d") ** 2).sum() / pl.col("n").sum()).sqrt().alias("rms_d"),
            pl.col("d").abs().max().alias("max_abs_d"),
            pl.when(sig).then(pl.col("d").abs()).max().alias("max_sig_d"),
            pl.len().alias("cells")]
    for t in tols:
        aggs.append((pl.when(sig & (pl.col("d").abs() > t)).then(pl.col("n")).otherwise(0).sum() / pl.col("n").sum())
                    .alias(f"frac_gt_{t}"))
    return c.group_by(["spec", "fold"]).agg(aggs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="C0,C1,C2,C3,C4,G2")
    ap.add_argument("--eval", default="work/eval")
    ap.add_argument("--set", default="phat", choices=["phat", "pvar", "n2"])
    ap.add_argument("--tol", default="0.005,0.01")
    ap.add_argument("--min-n", type=int, default=10000)
    ap.add_argument("--min-blocks", type=int, default=30)
    ap.add_argument("--out", default="notes/calibration_size")
    a = ap.parse_args()
    tols = [float(t) for t in a.tol.split(",")]
    rows = []
    for m in a.models.split(","):
        p = os.path.join(a.eval, m, "cells.parquet")
        if not os.path.exists(p):
            print(f"skip {m}: no {p}")
            continue
        cells = pl.read_parquet(p).filter(pl.col("set") == a.set)
        rows.append(summarise(cells, tols, a.min_n, a.min_blocks).with_columns(pl.lit(m).alias("model")))
    res = pl.concat(rows).sort(["spec", "model", "fold"])
    res.write_csv(f"{a.out}_{a.set}.tsv", separator="\t")
    t0 = f"frac_gt_{tols[-1]}"
    lines = [f"# Calibration by bias size, set {a.set} (cells n >= {a.min_n}, >= {a.min_blocks} blocks)", "",
             f"Per fold 0 / fold 1: rms d | max |d| | max |d| among cells with |zc| > 3 | share of sites in cells with "
             f"|d| > {tols[-1]} and |zc| > 3. Full table: {a.out}_{a.set}.tsv", "",
             "| spec | model | rms d | max abs d | max sig d | share > tol |", "|---|---|---|---|---|---|"]
    def fmt(x, nd=4):
        return "-" if x is None else f"{x:.{nd}f}"
    for (spec, model), g in res.group_by(["spec", "model"], maintain_order=True):
        g = g.sort("fold")
        cell = lambda col, nd=4: " / ".join(fmt(v, nd) for v in g[col].to_list())
        lines.append(f"| {spec} | {model} | {cell('rms_d')} | {cell('max_abs_d')} | {cell('max_sig_d')} | {cell(t0, 3)} |")
    open(f"{a.out}_{a.set}.md", "w").write("\n".join(lines) + "\n")
    # headline: per model, worst spec by rms_d (max over folds)
    worst = res.group_by(["model", "spec"]).agg(pl.col("rms_d").max()).sort("rms_d", descending=True)
    for m in a.models.split(","):
        w = worst.filter(pl.col("model") == m).head(3)
        if w.height:
            print(m, "median rms_d", round(float(res.filter(pl.col("model") == m)["rms_d"].median()), 4),
                  "worst:", [(s, round(r, 4)) for _, s, r in w.iter_rows()])
    print("wrote", f"{a.out}_{a.set}.md")


if __name__ == "__main__":
    main()
