#!/usr/bin/env python3
"""C0 floor: 3-mer x methylation cell frequencies of the three outcomes.
Not a candidate; the floor every candidate is compared with.

  c0_baseline.py fit   --train-fold k --out dir [--feat work/feat] [--ref n1|n1s]
  c0_baseline.py apply --chrom N --params dir/params.json --model C0 --held-val v [--feat ..] [--out work/eval]
                       [--held-col fold] [--slice 20000000] [--ref n1|n1s]

fit:   rows of <feat>/sample_chr*.parquet with <ref> == 1 (default n1; sample rows are all n1 == 1) and fold == k.
       Per cell (ctx3, methx): counts c0, c1, c2 of outcome 0 / 1 / 2 (n = c0 + c1 + c2). Smoothing: additive, toward the
       class-level frequency q of the cell's rate class (tcls: CpG transition, other transition, transversion; tcls is
       fixed by ctx3 x methx), P_k = (c_k + ALPHA q_k) / (n + ALPHA), ALPHA = 10 pseudo-sites (negligible for cells with
       thousands of training rows). q = raw outcome frequencies of all training rows of that tcls.
       Writes params.json: {"model": "C0", "train": {"col": "fold", "val": k[, "ref": r]}, "alpha", "class_freq" {tcls: [P0,
       P1, P2]}, "global_freq", "cells": [[ctx3, methx, n, P0, P1, P2], ...]}.
apply: same CLI, refusal rule and outputs as apply_eval.py (agg_chr{N}.parquet, ll_chr{N}.parquet under <out>/<model>/),
       built by apply_eval.aggregate unchanged. Per site P0, P1, P2 from the cell; cells not seen in training use the
       class-level frequency of the site's tcls (global frequency if the class was never seen). Then
       phat = P1 / (1 - P0), pobs = 1 - P0, lp0/lp1/lp2 = log P0/P1/P2, and m = pobs. C0 has no latent rate: pobs is used as
       the relative mutation-rate proxy for the de novo set (evaluate.py rescales sum m to the de novo total), which is
       close to proportional to the rate when P(observed) is small but compresses hypermutable (CpG) cells.
"""
import argparse
import glob
import json
import os

import numpy as np
import polars as pl
import pyarrow.parquet as pq

import apply_eval

D = os.path.dirname(os.path.abspath(__file__))
ALPHA = 10.0
N_CTX3, N_METHX, N_TCLS = 96, 52, 3


def fit_table(df, alpha=ALPHA):
    """df: training rows with ctx3, methx, tcls, outcome. Returns the params dict (without 'train')."""
    tot = df.group_by("outcome").agg(pl.len().alias("c"))
    gc = np.zeros(3)
    for o, c in tot.iter_rows():
        gc[o] += c
    glob_f = gc / gc.sum()
    cls = df.group_by(["tcls", "outcome"]).agg(pl.len().alias("c"))
    cc = np.zeros((N_TCLS, 3))
    for t, o, c in cls.iter_rows():
        cc[t, o] += c
    class_freq = {}
    for t in range(N_TCLS):
        if cc[t].sum() > 0:
            class_freq[str(t)] = (cc[t] / cc[t].sum()).tolist()
    cell = (df.group_by(["ctx3", "methx", "tcls", "outcome"]).agg(pl.len().alias("c")))
    counts = {}
    for c3, mx, t, o, c in cell.iter_rows():
        k = (int(c3), int(mx))
        e = counts.setdefault(k, [int(t), np.zeros(3)])
        if e[0] != t:
            raise SystemExit(f"cell ctx3={c3} methx={mx} has more than one tcls")
        e[1][o] += c
    cells = []
    for (c3, mx), (t, c) in sorted(counts.items()):
        q = np.asarray(class_freq.get(str(t), glob_f))
        p = (c + alpha * q) / (c.sum() + alpha)
        cells.append([c3, mx, int(c.sum()), *p.tolist()])
    return {"model": "C0", "alpha": alpha, "global_freq": glob_f.tolist(), "class_freq": class_freq, "cells": cells}


def predict(df, par):
    """Returns the same dict as apply_eval.predict."""
    tab = np.full((N_CTX3, N_METHX, 3), np.nan)
    for c3, mx, _, p0, p1, p2 in par["cells"]:
        tab[c3, mx] = (p0, p1, p2)
    cls = np.tile(np.asarray(par["global_freq"]), (N_TCLS, 1))
    for t, v in par["class_freq"].items():
        cls[int(t)] = v
    c3 = df["ctx3"].to_numpy().astype(np.int64)
    mx = df["methx"].to_numpy().astype(np.int64)
    tc = df["tcls"].to_numpy().astype(np.int64)
    P = tab[c3, mx]
    miss = np.isnan(P[:, 0])
    if miss.any():
        P[miss] = cls[tc[miss]]
    P = np.maximum(P, 1e-300)
    P0, P1, P2 = P[:, 0], P[:, 1], P[:, 2]
    pobs = 1.0 - P0
    phat = P1 / pobs
    if not (np.isfinite(phat).all() and (pobs > 0).all()):
        raise SystemExit("non-finite predictions")
    return {"m": pobs, "lp0": np.log(P0), "lp1": np.log(P1), "lp2": np.log(P2), "pobs": pobs, "phat": phat}


def cmd_fit(a):
    paths = sorted(glob.glob(os.path.join(a.feat, "sample_chr*.parquet")))
    if not paths:
        raise SystemExit(f"no sample files in {a.feat}")
    df = (pl.scan_parquet(paths).filter((pl.col(a.ref) == 1) & (pl.col("fold") == a.train_fold))
          .select("ctx3", "methx", "tcls", "outcome").collect())
    if df.height == 0:
        raise SystemExit("no training rows")
    par = fit_table(df)
    train = {"col": "fold", "val": a.train_fold}
    if a.ref != "n1":
        train["ref"] = a.ref
    par = {"train": train, "rows": df.height, **par}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "params.json"), "w") as fh:
        json.dump(par, fh)
    # training log-likelihood per site (three-outcome), for reference
    pr = predict(df, par)
    y = df["outcome"].to_numpy()
    ll = np.where(y == 0, pr["lp0"], np.where(y == 1, pr["lp1"], pr["lp2"]))
    print(json.dumps({"rows": df.height, "cells": len(par["cells"]), "ll3_per_site_train": float(ll.mean()),
                      "class_freq": par["class_freq"]}))


def cmd_apply(a):
    c = f"chr{a.chrom}"
    par = json.load(open(a.params))
    if par.get("model") != "C0":
        raise SystemExit(f"{a.params} is not a C0 params file")
    tr = par.get("train")
    if not tr or tr.get("col") != a.held_col or tr.get("val") == a.held_val:
        raise SystemExit(f"params trained on {tr}; refusing to score {a.held_col} == {a.held_val}")
    if tr.get("ref", "n1") != a.ref:
        print(f"note: params fitted on ref {tr.get('ref', 'n1')}, scoring with --ref {a.ref}", flush=True)
    od = os.path.join(a.out, a.model)
    os.makedirs(od, exist_ok=True)
    need = sorted({k for s in apply_eval.SPECS for k in s} | {"fold", "block", "outcome", "n1", "n1s", "n2", "dnm",
                                                              "ctx3", "methx", "tcls", a.held_col})
    pf = pq.ParquetFile(os.path.join(a.feat, f"{c}.parquet"))
    aggs, lls = [], []
    for batch in pf.iter_batches(batch_size=a.slice, columns=need):
        df = pl.from_arrow(batch).filter(pl.col(a.held_col) == a.held_val)
        if df.height == 0:
            continue
        g, ll = apply_eval.aggregate(df, predict(df, par), a.ref)
        aggs.append(g)
        lls.append(ll)
    if not aggs:
        raise SystemExit(f"no rows with {a.held_col} == {a.held_val} on {c}")
    keys = ["set", "spec", "key", "fold", "block"]
    agg = pl.concat(aggs).group_by(keys).agg(pl.col("n").sum(), pl.col("O").sum(), pl.col("E").sum(), pl.col("V").sum())
    agg.write_parquet(os.path.join(od, f"agg_{c}.parquet"))
    pl.concat(lls).group_by(["fold", "block"]).agg(pl.col("n3").sum(), pl.col("ll3").sum(), pl.col("nobs").sum(),
                                                   pl.col("llobs").sum()).write_parquet(os.path.join(od, f"ll_{c}.parquet"))
    print(c, a.model, "done", agg.height, "agg rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--train-fold", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--feat", default=os.path.join(D, "work", "feat"))
    f.add_argument("--ref", choices=["n1", "n1s"], default="n1")
    g = sp.add_parser("apply")
    g.add_argument("--chrom", type=int, required=True)
    g.add_argument("--params", required=True)
    g.add_argument("--model", default="C0")
    g.add_argument("--feat", default=os.path.join(D, "work", "feat"))
    g.add_argument("--out", default=os.path.join(D, "work", "eval"))
    g.add_argument("--held-col", default="fold")
    g.add_argument("--held-val", type=int, required=True)
    g.add_argument("--slice", type=int, default=20_000_000)
    g.add_argument("--ref", choices=["n1", "n1s"], default="n1")
    a = ap.parse_args()
    {"fit": cmd_fit, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
