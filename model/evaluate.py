#!/usr/bin/env python3
"""Evaluation from apply_eval.py block-level aggregates.

  evaluate.py summary --model C1 [--eval work/eval]      -> work/eval/C1/summary.json, cells.parquet
  evaluate.py compare --a C1 --b C2                      -> dLL per site and cluster SE per fold (B minus A)

Calibration (sets phat, pvar, n2): per spec x key x fold cell, n, O, E, V, d = (O-E)/n, z = (O-E)/sqrt(V),
cluster-robust Vc = G/(G-1) * sum over 1-Mb blocks of (O_b - E_b)^2, zc = (O-E)/sqrt(Vc). Within fold only, never pooled.
Spec passes (phat, pvar): disp_c = mean(zc^2) < 2 and max |zc| <= 4 over cells with n >= 10,000 and >= 30 blocks.
De novo (set dnm): E is the summed relative rate m, scaled per spec and fold so that sum E = sum O; then
z = (O-E)/sqrt(E (1 - share)) (multinomial), over cells with E >= 20; dispersion reported.
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import polars as pl

D = os.path.dirname(os.path.abspath(__file__))


EXPECTED = [f"chr{i}" for i in range(1, 23)]


def load(evald, model, kind, expected=None):
    paths = sorted(glob.glob(os.path.join(evald, model, f"{kind}_chr*.parquet")))
    if not paths:
        raise SystemExit(f"no {kind} files for {model}")
    have = sorted(os.path.basename(p)[len(kind) + 1:-8] for p in paths)
    if expected and sorted(expected) != have:
        raise SystemExit(f"{model} {kind}: chromosomes {have} != expected {sorted(expected)}")
    return pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed"), len(paths)


def cells(agg):
    cal = agg.filter(pl.col("set") != "dnm")
    blk = cal.with_columns((pl.col("O") - pl.col("E")).alias("r"))
    c = blk.group_by(["set", "spec", "key", "fold"]).agg(
        pl.col("n").sum(), pl.col("O").sum(), pl.col("E").sum(), pl.col("V").sum(),
        (pl.col("r") ** 2).sum().alias("S2"), pl.len().alias("G"))
    c = c.with_columns(
        ((pl.col("O") - pl.col("E")) / pl.col("n")).alias("d"),
        ((pl.col("O") - pl.col("E")) / pl.col("V").sqrt()).alias("z"),
        pl.when(pl.col("G") > 1).then(pl.col("S2") * pl.col("G") / (pl.col("G") - 1)).alias("Vc"))
    c = c.with_columns(((pl.col("O") - pl.col("E")) / pl.col("Vc").sqrt()).alias("zc"),
                       (pl.col("Vc").sqrt() / pl.col("n")).alias("se_d"))
    return c


def dnm_cells(agg):
    d = agg.filter(pl.col("set") == "dnm").group_by(["spec", "key", "fold"]).agg(pl.col("n").sum(), pl.col("O").sum(),
                                                                                  pl.col("E").sum())
    tot = d.group_by(["spec", "fold"]).agg(pl.col("O").sum().alias("TO"), pl.col("E").sum().alias("TE"))
    d = d.join(tot, on=["spec", "fold"]).with_columns((pl.col("E") / pl.col("TE")).alias("share"))
    d = d.with_columns((pl.col("share") * pl.col("TO")).alias("Es"))
    return d.with_columns((pl.col("O") / pl.col("Es")).alias("oe"),
                          ((pl.col("O") - pl.col("Es")) / (pl.col("Es") * (1 - pl.col("share"))).sqrt()).alias("z"))


def summary(a):
    exp = [f"chr{c}" for c in a.chroms.split(",")] if a.chroms else EXPECTED
    agg, nchr = load(a.eval, a.model, "agg", exp)
    c = cells(agg)
    c.write_parquet(os.path.join(a.eval, a.model, "cells.parquet"))
    rep = {"model": a.model, "chromosomes": nchr, "calibration": {}, "dnm": {}}
    ok = c.filter((pl.col("n") >= a.min_n) & (pl.col("G") >= 30))
    for (st, sp, fo), g in ok.group_by(["set", "spec", "fold"], maintain_order=True):
        zc = g["zc"].drop_nulls().to_numpy()
        n = g["n"].to_numpy().astype(float)
        dd = g["d"].to_numpy()
        r = {"cells": g.height, "rms_d": float(math.sqrt(np.sum(n * dd * dd) / n.sum())),
             "disp_c": float(np.mean(zc ** 2)) if len(zc) else None,
             "max_abs_zc": float(np.max(np.abs(zc))) if len(zc) else None,
             "median_se_d": float(np.median(g["se_d"].drop_nulls().to_numpy())) if len(zc) else None}
        if st in ("phat", "pvar") and r["disp_c"] is not None:
            r["pass"] = bool(r["disp_c"] < 2 and r["max_abs_zc"] <= 4)
        rep["calibration"].setdefault(st, {}).setdefault(sp, {})[str(fo)] = r
    d = dnm_cells(agg).filter(pl.col("Es") >= 20)
    d.write_parquet(os.path.join(a.eval, a.model, "dnm_cells.parquet"))
    for (sp, fo), g in d.group_by(["spec", "fold"], maintain_order=True):
        z = g["z"].drop_nulls().to_numpy()
        rep["dnm"].setdefault(sp, {})[str(fo)] = {"cells": g.height, "disp": float(np.mean(z ** 2)) if len(z) else None,
                                                  "max_abs_z": float(np.max(np.abs(z))) if len(z) else None,
                                                  "dnm": float(g["O"].sum())}
    ll, _ = load(a.eval, a.model, "ll")
    rep["loglik"] = {str(f): {"ll3_per_site": float(g["ll3"].sum() / g["n3"].sum()) if g["n3"].sum() > 0 else None,
                              "llobs_per_site": float(g["llobs"].sum() / g["nobs"].sum()),
                              "n3": int(g["n3"].sum()), "nobs": int(g["nobs"].sum())}
                     for (f,), g in ll.group_by(["fold"], maintain_order=True)}
    with open(os.path.join(a.eval, a.model, "summary.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    fails = [(st, sp, fo) for st in ("phat", "pvar") for sp, v in rep["calibration"].get(st, {}).items()
             for fo, r in v.items() if r.get("pass") is not True]
    # a spec x fold with no evaluable cell is a failure, not a silent omission
    allspec = agg.select("set", "spec", "fold").unique()
    for st, sp, fo in allspec.filter(pl.col("set").is_in(["phat", "pvar"])).iter_rows():
        if str(fo) not in rep["calibration"].get(st, {}).get(sp, {}):
            rep["calibration"].setdefault(st, {}).setdefault(sp, {})[str(fo)] = {"cells": 0, "pass": False,
                                                                               "note": "no cell with n >= min_n and >= 30 blocks"}
            fails.append((st, sp, str(fo)))
    rep["n_fail"] = len(fails)
    with open(os.path.join(a.eval, a.model, "summary.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({"model": a.model, "loglik": rep["loglik"], "n_fail": len(fails), "fails": fails[:40]}, indent=1))


def compare(a):
    la, _ = load(a.eval, a.a, "ll")
    lb, _ = load(a.eval, a.b, "ll")
    j = la.join(lb, on=["fold", "block"], suffix="_b")
    if j.height != la.height or j.height != lb.height:
        raise SystemExit("models cover different blocks")
    out = {}
    pairs = [("llobs", "nobs")]
    if j["n3"].sum() > 0 and j["n3_b"].sum() > 0:   # G (boosting) has no three-outcome likelihood
        pairs.insert(0, ("ll3", "n3"))
    for col, ncol in pairs:
        if not (j[ncol] == j[ncol + "_b"]).all():
            raise SystemExit(f"{ncol} differs between models: not the same sites")
        for (f,), g in j.group_by(["fold"], maintain_order=True):
            D_ = (g[col + "_b"] - g[col]).to_numpy()
            nc = g[ncol].to_numpy().astype(float)
            N = nc.sum()
            dbar = D_.sum() / N
            G = len(D_)
            se = math.sqrt(np.sum((D_ - nc * dbar) ** 2) * G / (G - 1)) / N
            out.setdefault(col, {})[str(f)] = {"dll_per_site": dbar, "se": se, "z": dbar / se if se > 0 else None,
                                               "b_beats_a": bool(dbar > 3 * se)}
    res = {"a": a.a, "b": a.b, **out,
           "b_beats_a_both_folds": {k: all(v["b_beats_a"] for v in out[k].values()) for k in out}}
    os.makedirs(os.path.join(a.eval, "compare"), exist_ok=True)
    with open(os.path.join(a.eval, "compare", f"{a.a}_vs_{a.b}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("summary")
    s.add_argument("--model", required=True)
    s.add_argument("--eval", default=os.path.join(D, "work", "eval"))
    s.add_argument("--min-n", type=int, default=10000)
    s.add_argument("--chroms", default=None, help="comma list of expected chromosome numbers (default 1-22)")
    c = sp.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--eval", default=os.path.join(D, "work", "eval"))
    a = ap.parse_args()
    {"summary": summary, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
