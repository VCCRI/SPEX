#!/usr/bin/env python3
"""Island refit of the comparison models, step 2 (after island_refit.py refitted V1ss).
Models: C11 (no offsets), V1 (C11 + V1 fine offsets, work/v1fine), V4 (C11dn, no offsets), V5 (C11dn + its offsets,
work/v1fine_c11dn). For each model and training fold t, the island half of layer-B cgi6 (levels 12-23) is refitted on all N1
island observed SNVs of fold t, every other parameter fixed at {base}_f{t} (offsets: set t, dbin 1-5 x cls7, added to log m
before the clamp as dnm_offsets.py), ridge as the original fit. Fitter as island_refit.py.

  island_refit_comparison.py fit            work/q50/levels.tsv, notes/q50_island_refit.md
  island_refit_comparison.py patch CHROM..  work/q50/obs_chrN.parquet: the chromosome's observed SNVs (export_q32 order) with phat_c11, phat_v1
                            (= export_q32 phat_c11dn_fine), phat_v4 (= q32_c11dn export phat_c11nx) recomputed with the refitted
                            levels of the other fold at island rows, and dl_<model> = new - old level (0 off islands)
"""
import json
import os
import sys

import numpy as np
import polars as pl
from scipy.optimize import minimize

os.chdir(os.path.dirname(os.path.abspath(__file__)))
MOD = {"C11": ("C11", None), "V1": ("C11", "work/v1fine"), "V4": ("C11dn", None), "V5": ("C11dn", "work/v1fine_c11dn")}
par = {(b, t): json.load(open(f"work/fit/{b}_f{t}/params.json")) for b in ("C11", "C11dn") for t in (0, 1)}
off = {}
for m, (b, od) in MOD.items():
    for t in (0, 1):
        a = np.zeros((9, 7))
        if od:
            o = pl.read_csv(f"{od}/offsets.tsv", separator="\t").filter(pl.col("set") == t)
            assert o.height == 35
            for r in o.iter_rows(named=True):
                a[r["dbin"], r["cls7"]] = r["off"]
        off[m, t] = a


def terms(d, m, t):
    b = MOD[m][0]
    ea = np.clip(d[f"ea_{b}{t}"].to_numpy() + off[m, t][d["dbin"].to_numpy(), d["cls7"].to_numpy()], -30, 15)
    th = d[f"th_{b}{t}"].to_numpy()
    l1p = np.log1p(np.exp(ea) * th)
    pobs = -np.expm1(-l1p / th)
    c1 = ea - (1 / th + 1) * l1p
    return d[f"ebr_{b}{t}"].to_numpy(), c1, pobs, d["outcome"].to_numpy(), d["cgi6"].to_numpy() - 12


def ll(w, ebr, c1, pobs, y, lv):
    e = ebr + w[lv]
    eb = np.clip(e, -20, 20)
    lp1 = -np.logaddexp(0, -eb) + c1
    p1 = np.exp(lp1)
    p2 = np.maximum(pobs - p1, 1e-300)
    l = np.where(y == 1, lp1, np.log(p2))
    g = (1 - 1 / (1 + np.exp(-eb))) * np.where(y == 1, 1.0, np.where(pobs - p1 > 1e-300, -p1 / p2, 0.0)) * (np.abs(e) < 20)
    return l, g


def old(m, t):
    return np.asarray(par[MOD[m][0], t]["B"]["cgi6"][12:], float)


if sys.argv[1] == "patch":
    lv = pl.read_csv("work/q50/levels.tsv", separator="\t")
    new = {(m, t): lv.filter((pl.col("model") == m) & (pl.col("fold") == t)).sort("level")["new"].to_numpy() for m in MOD for t in (0, 1)}
    for chrom in map(int, sys.argv[2:]):
        c, t = f"chr{chrom}", 1 - chrom % 2
        d = pl.read_parquet(f"work/q50/rows_{c}.parquet")
        x = pl.read_parquet(f"work/export_q32/{c}.parquet", columns=["pos", "alt_g", "phat_c11", "phat_c11dn_fine"])
        v4 = pl.read_parquet(f"work/q32_c11dn/export_q32/{c}.parquet", columns=["pos", "alt_g", "phat_c11nx"])
        assert (x["pos"] == v4["pos"]).all() and (x["alt_g"] == v4["alt_g"]).all()
        i = d["oi"].to_numpy()
        assert (x["pos"].to_numpy()[i] == d["pos"].to_numpy()).all()
        out = x.select("pos", "alt_g")
        for m, col in (("C11", x["phat_c11"]), ("V1", x["phat_c11dn_fine"]), ("V4", v4["phat_c11nx"]), ("V5", None)):
            a = terms(d, m, t)
            dl = np.zeros(x.height, np.float32)
            dl[i] = (new[m, t] - old(m, t))[a[4]]
            out = out.with_columns(pl.Series(f"dl_{m.lower()}", dl))
            if col is None:   # no stored V5 phat for all observed rows; its levels must equal V4's (N1 has no dbin 1-5 rows)
                assert np.abs(new["V5", t] - new["V4", t]).max() < 1e-4
                continue
            p0, p1 = (np.exp(ll(w, *a[:3], np.ones_like(a[3]), a[4])[0]) / a[2] for w in (old(m, t), new[m, t]))
            dmax = float(np.abs(p0 - col.to_numpy()[i]).max())
            assert dmax < 1e-5, (c, m, dmax)
            ph = col.to_numpy().astype(np.float64)
            ph[i] = p1
            out = out.with_columns(pl.Series(f"phat_{m.lower()}", ph.astype(np.float32)))
            print(c, m, len(i), "island rows; old reproduced to", f"{dmax:.1e}", "; max change", f"{np.abs(p1 - p0).max():.3f}", flush=True)
        out.write_parquet(f"work/q50/obs_{c}.parquet.tmp")
        os.replace(f"work/q50/obs_{c}.parquet.tmp", f"work/q50/obs_{c}.parquet")
    sys.exit()

R = pl.concat([pl.read_parquet(f"work/q50/rows_chr{c}.parquet") for c in range(1, 23)])
N1 = R.filter(pl.col("n1") == 1)
for b in ("C11", "C11dn"):   # rows reproduce the stored phat under the current levels
    for t in (0, 1):
        a = terms(R, "C11" if b == "C11" else "V4", t)
        p = np.exp(ll(old("C11" if b == "C11" else "V4", t), *a[:3], np.ones_like(a[3]), a[4])[0]) / a[2]
        assert np.abs(p - R[f"phat_{b}{t}"].to_numpy()).max() < 1e-8
lam = {m: par[MOD[m][0], 0]["spec"]["B"]["cgi6"][1] for m in MOD}
new, rows = {}, []
S = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
L = ["# q50 island refit of C11, V1, V4 and V5 (as q49 for V1ss)", "",
     "Script island_refit_comparison.py (rows from island_extract_comparison.py). Fold t levels fitted on the N1 island observed SNVs of fold t under the model's",
     "fold-t parameters (offsets of set t for V1 / V5), all else fixed, ridge as the original fit. Held out: fold h scored with fold",
     "1 - h, old vs new levels. V1 and C11 share C11's layer B, V4 and V5 share C11dn's. N1 has no rows within 500 bp of an exon (dbin 1-5), where the",
     "offsets act, so V1's levels equal C11's and V5's equal V4's. Levels 21-23 (CpG T>N) have no sites.", ""]
for m in MOD:
    for t in (0, 1):
        a = terms(N1.filter(pl.col("chrom") % 2 == t), m, t)

        def f(w):
            l, g = ll(w, *a)
            return -l.sum() + lam[m] * (w ** 2).sum(), -np.bincount(a[4], g, 12) + 2 * lam[m] * w

        r = minimize(f, old(m, t), jac=True, method="L-BFGS-B", options={"gtol": 1e-8, "maxiter": 500})
        assert r.success, r.message
        new[m, t] = r.x
        rows += [{"model": m, "fold": t, "level": 12 + i, "old": old(m, t)[i], "new": float(r.x[i])} for i in range(12)]
pl.DataFrame(rows).write_csv("work/q50/levels.tsv", separator="\t")
L += ["## Levels (logit pi), old (2% sample) -> new, fold 0 / fold 1", "", "| level | class | " + " | ".join(MOD) + " |", "|---|---|" + "---|" * len(MOD)]
for i in range(9):
    L.append(f"| {12 + i} | {('CpG ' if i >= 6 else '') + S[i % 6]} | " + " | ".join(
        " / ".join(f"{old(m, t)[i]:+.3f} -> {new[m, t][i]:+.3f}" for t in (0, 1)) for m in MOD) + " |")
L += ["", "## Held-out log-likelihood change, N1 island observed SNVs", "", "| model | fold 0 | fold 1 | per site |", "|---|---|---|---|"]
for m in MOD:
    dd, nn = [], 0
    for h in (0, 1):
        a = terms(N1.filter(pl.col("chrom") % 2 == h), m, 1 - h)
        dd.append(ll(new[m, 1 - h], *a)[0].sum() - ll(old(m, 1 - h), *a)[0].sum())
        nn += len(a[3])
    L.append(f"| {m} | {dd[0]:+.1f} | {dd[1]:+.1f} | {sum(dd) / nn:+.2e} |")
open("notes/q50_island_refit.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
