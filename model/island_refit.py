#!/usr/bin/env python3
"""Island refit, step 2: refit the island half of the layer-B cgi6 term (levels 12-23: island x CpG x sub6) on all N1 island
observed SNVs of fold t, every other parameter fixed at V1ss_f{t}, with the fit's own ridge (lambda ||w||^2, lambda from the spec).
Only observed rows matter: log P(unobserved) does not depend on layer B.

  island_refit.py fit       work/q49/levels.tsv, notes/q49_island_refit.md (levels vs the 2%-sample fit; held-out N1 island log-lik)
  island_refit.py install   writes the levels into work/fit/V1ss_f{t} and V1ssrel_f{t} (old params kept as V1ss1_f{t}, V1ssrel1_f{t})
"""
import json
import os
import shutil
import sys

import numpy as np
import polars as pl
from scipy.optimize import minimize

os.chdir(os.path.dirname(os.path.abspath(__file__)))
LV = list(range(12, 24))

if sys.argv[1] == "install":
    lv = pl.read_csv("work/q49/levels.tsv", separator="\t")
    for t in (0, 1):
        w = lv.filter(pl.col("fold") == t).sort("level")["new"].to_list()
        for name in ("V1ss", "V1ssrel"):
            d, old = f"work/fit/{name}_f{t}", f"work/fit/{name}1_f{t}"
            if not os.path.exists(old):
                shutil.copytree(d, old)
            p = json.load(open(f"{old}/params.json"))
            cur = json.load(open(f"{d}/params.json"))
            assert p["train"]["val"] == t and "island_refit" not in p["train"] and len(w) == 12
            assert np.allclose(lv.filter(pl.col("fold") == t).sort("level")["old"].to_list(), p["B"]["cgi6"][12:])
            assert p["A"] == cur["A"] and {k: v for k, v in p["B"].items() if k != "cgi6"} == {k: v for k, v in cur["B"].items() if k != "cgi6"}
            p["B"]["cgi6"] = p["B"]["cgi6"][:12] + w
            p["train"]["island_refit"] = "work/q49/levels.tsv: cgi6 levels 12-23 refitted on all N1 island SNVs of this fold (q49)"
            json.dump(p, open(f"{d}/params.json.tmp", "w"))
            os.replace(f"{d}/params.json.tmp", f"{d}/params.json")
            print(name, t, [round(x, 4) for x in w])
    sys.exit()

R = pl.concat([pl.read_parquet(f"work/q49/rows_chr{c}.parquet") for c in range(1, 23)]).filter((pl.col("cgi") == 1) & (pl.col("n1") == 1))
par = {t: json.load(open(f"work/fit/V1ss_f{t}/params.json")) for t in (0, 1)}
assert all("island_refit" not in par[t]["train"] for t in (0, 1))
lam = par[0]["spec"]["B"]["cgi6"][1]


def terms(d, t):
    ea, ebr, th = (np.clip(d[f"{k}{t}"].to_numpy(), -30, 15) if k == "ea" else d[f"{k}{t}"].to_numpy() for k in ("ea", "ebr", "th"))
    l1p = np.log1p(np.exp(ea) * th)
    pobs = -np.expm1(-l1p / th)
    c1 = ea - (1 / th + 1) * l1p
    return ebr, c1, pobs, d["outcome"].to_numpy(), d["cgi6"].to_numpy() - 12


def ll(w, ebr, c1, pobs, y, lv):
    e = ebr + w[lv]
    eb = np.clip(e, -20, 20)
    lp1 = -np.logaddexp(0, -eb) + c1
    p1 = np.exp(lp1)
    p2 = np.maximum(pobs - p1, 1e-300)
    l = np.where(y == 1, lp1, np.log(p2))
    g = (1 - 1 / (1 + np.exp(-eb))) * np.where(y == 1, 1.0, np.where(pobs - p1 > 1e-300, -p1 / p2, 0.0)) * (np.abs(e) < 20)
    return l, g


for t in (0, 1):   # the rows must reproduce the current phat with the current levels (stale rows or params fail here)
    ebr, c1, pobs, y, lv = terms(R, t)
    p1 = np.exp(ll(np.asarray(par[t]["B"]["cgi6"][12:], float), ebr, c1, pobs, np.ones_like(y), lv)[0])
    d = float(np.abs(p1 / pobs - R[f"phat{t}"].to_numpy()).max())
    assert d < 1e-8, d
new = {}
for t in (0, 1):
    ebr, c1, pobs, y, lv = terms(R.filter(pl.col("chrom") % 2 == t), t)
    w0 = np.asarray(par[t]["B"]["cgi6"][12:], float)

    def f(w):
        l, g = ll(w, ebr, c1, pobs, y, lv)
        return -l.sum() + lam * (w ** 2).sum(), -np.bincount(lv, g, 12) + 2 * lam * w

    r = minimize(f, w0, jac=True, method="L-BFGS-B", options={"gtol": 1e-8, "maxiter": 500})
    assert r.success, r.message
    new[t] = r.x
    print("fold", t, "rows", len(y), "nll", f(w0)[0], "->", r.fun, r.message)

S = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
rows, L = [], ["# q49 island refit: island half of layer-B cgi6 refitted on all N1 island SNVs", "",
               "Script island_refit.py (rows from island_extract.py). Fold t levels fitted on the N1 island observed SNVs of fold t (chromosomes with",
               f"chrom % 2 == t) under V1ss_f{{t}}, all other parameters fixed, ridge lambda {lam} as in the original fit. Held out: fold h rows",
               "scored with params f{1-h}, old (2%-sample) vs new levels. Log-lik is over observed rows; unobserved rows do not depend on layer B.", "",
               "## Levels (logit pi shift)", "", "| level | class | N1 island observed (fold 0 / 1) | old f0 | new f0 | old f1 | new f1 |", "|---|---|---|---|---|---|---|"]
for i in range(12):
    lab = ("CpG " if i >= 6 else "non-CpG ") + S[i % 6]
    nn = [R.filter((pl.col("chrom") % 2 == t) & (pl.col("cgi6") == 12 + i)).height for t in (0, 1)]
    if not sum(nn):
        continue
    o = [par[t]["B"]["cgi6"][12 + i] for t in (0, 1)]
    L.append(f"| {12 + i} | {lab} | {nn[0]:,} / {nn[1]:,} | {o[0]:+.3f} | {new[0][i]:+.3f} | {o[1]:+.3f} | {new[1][i]:+.3f} |")
for t in (0, 1):
    for i in range(12):
        rows.append({"fold": t, "level": 12 + i, "old": par[t]["B"]["cgi6"][12 + i], "new": float(new[t][i])})
pl.DataFrame(rows).write_csv("work/q49/levels.tsv", separator="\t")

L += ["", "## Held-out log-likelihood, N1 island observed SNVs", "", "| held-out fold | rows | old | new | change | per site |", "|---|---|---|---|---|---|"]
tot = [0, 0, 0]
for h in (0, 1):
    t = 1 - h
    a = terms(R.filter(pl.col("chrom") % 2 == h), t)
    lo, ln = ll(np.asarray(par[t]["B"]["cgi6"][12:], float), *a)[0].sum(), ll(new[t], *a)[0].sum()
    tot = [tot[0] + len(a[3]), tot[1] + lo, tot[2] + ln]
    L.append(f"| {h} | {len(a[3]):,} | {lo:.1f} | {ln:.1f} | {ln - lo:+.1f} | {(ln - lo) / len(a[3]):+.2e} |")
L.append(f"| both | {tot[0]:,} | {tot[1]:.1f} | {tot[2]:.1f} | {tot[2] - tot[1]:+.1f} | {(tot[2] - tot[1]) / tot[0]:+.2e} |")
open("notes/q49_island_refit.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
