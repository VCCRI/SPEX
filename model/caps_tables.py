#!/usr/bin/env python3
"""CAPS by class, region and LOEUF decile for the models exported by export_caps.py and phat_v2 (released), from
work/export_<TAG>/chr{N}.parquet + work/annot_q29/chr{N}.parquet. SE: ratio-mean cluster SE over 1-Mb blocks (chrom x block).
Writes notes/<TAG>_caps.md and notes/<TAG>_caps.tsv. Stage 1 (per chromosome sums) is cached in work/export_<TAG>/<TAG>_sums.parquet.
"""
import os
import sys

import numpy as np
import polars as pl

os.chdir(os.path.dirname(os.path.abspath(__file__)))
TAG = sys.argv[1] if len(sys.argv) > 1 else "v1ss"   # export tag: work/export_<TAG> (q30 = work/export_q30, models C8, C10B, C10noB)
NAME = {"q30": {"c8": "C8", "c10b": "C10B", "c10nob": "C10noB"},
        "q31": {"c11": "C11"},
        "v5": {"v5": "V5"}, "v1": {"v1": "V1"}, "v1ss": {"v1ss": "V1ss"}, "v6": {"c11syna": "V6a", "c11synb": "V6b"},
        "rl": {"v1ss": "V1ss", "rla": "RL-MAPS", "rlab": "RL-MAPS-bin", "rlb": "RL-SPEX", "rlbs": "RL-SPEX-slope"}}[TAG] | {"ie": "phat_v2"}
M = list(NAME)
PASS = len(sys.argv) > 2 and sys.argv[2] == "pass"   # filter-passing SNVs only (ie == 2) -> notes/{TAG}_pass_caps.*
OT = f"{TAG}_pass" if PASS else TAG
cache = f"work/export_{TAG}/{OT}_sums.parquet"
src = [f"work/{d}/chr{c}.parquet" for d in (f"export_{TAG}", "annot_q29") for c in range(1, 23)]
if not os.path.exists(cache) or (all(map(os.path.exists, src)) and os.path.getmtime(cache) < max(map(os.path.getmtime, src))):
    parts = []
    for c in range(1, 23):
        e = pl.read_parquet(f"work/export_{TAG}/chr{c}.parquet", columns=["pos", "cls", "n1", "ie", "single", "block"] + [f"phat_{m}" for m in M])
        a = pl.read_parquet(f"work/annot_q29/chr{c}.parquet")
        assert a.height == e.height and (a["pos"] == e["pos"]).all(), c
        assert e["ie"].min() > 0, c   # every observed SNV has a phat_v2 row
        e = e.with_columns(a["reg"], a["dec"], pl.lit(c).alias("chrom"))
        if PASS:
            e = e.filter(pl.col("ie") == 2)
        parts.append(e.group_by("cls", "n1", "reg", "dec", "chrom", "block").agg(
            pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
            *[pl.col(f"phat_{m}").cast(pl.Float64).fill_nan(None).sum().alias(f"E_{m}") for m in M]))
        print("chr", c, e.height, flush=True)
    pl.concat(parts).write_parquet(cache)
d = pl.read_parquet(cache)


def infl(sub, m):
    g = sub.group_by("chrom", "block").agg(pl.col("n").sum(), pl.col("O").sum(), pl.col(f"E_{m}").sum())
    n = g["n"].sum()
    dd = (g["O"] - g[f"E_{m}"]).to_numpy()
    b = dd.sum() / n
    return n, b, g.select("chrom", "block").with_columns(pl.Series("u", (dd - g["n"].to_numpy() * b) / n))


def se(u):
    G = len(u)
    return float(np.sqrt(G / (G - 1) * (u ** 2).sum()))


def diff(fa, fb, m):
    na, a, ua = infl(d.filter(fa), m)
    _, b, ub = infl(d.filter(fb), m)
    j = ua.join(ub, on=["chrom", "block"], how="full", coalesce=True).fill_null(0)
    return na, a - b, se((j["u"] - j["u_right"]).to_numpy())


cls = pl.col("cls")
groups = {"syn": cls == 1, "mis": cls == 2, "lof": cls == 3, "intronic": cls == 5, "intergenic non-N1": (cls == 0) & (pl.col("n1") == 0),
          "N1 control": pl.col("n1") == 1, "5' UTR": (pl.col("reg") & 1) > 0, "3' UTR": (pl.col("reg") & 2) > 0,
          "promoter (TSS +-1 kb)": (pl.col("reg") & 4) > 0, "splice region": (pl.col("reg") & 8) > 0}
for k in range(1, 11):
    groups[f"syn LOEUF {k}"] = (cls == 1) & (pl.col("dec") == k)
for k in range(1, 11):
    groups[f"mis LOEUF {k}"] = (cls == 2) & (pl.col("dec") == k)
contrasts = {"mis - syn": (cls == 2, cls == 1), "lof - syn": (cls == 3, cls == 1),
             "syn LOEUF 1 - 10": ((cls == 1) & (pl.col("dec") == 1), (cls == 1) & (pl.col("dec") == 10)),
             "mis LOEUF 1 - 10": ((cls == 2) & (pl.col("dec") == 1), (cls == 2) & (pl.col("dec") == 10))}
rows = []
for g, f in groups.items():
    for m in M:
        n, b, u = infl(d.filter(f), m)
        rows.append({"group": g, "model": NAME[m], "n": n, "caps": b, "se": se(u["u"].to_numpy())})
for g, (fa, fb) in contrasts.items():
    for m in M:
        n, b, s = diff(fa, fb, m)
        rows.append({"group": g, "model": NAME[m], "n": n, "caps": b, "se": s})
t = pl.DataFrame(rows)
t.write_csv(f"notes/{OT}_caps.tsv", separator="\t")
w = t.pivot(on="model", index=["group", "n"], values="caps", aggregate_function="first")
s = t.pivot(on="model", index="group", values="se", aggregate_function="first")
with open(f"notes/{OT}_caps.md", "w") as fh:
    fh.write(f"# {TAG}: CAPS by class, region and LOEUF decile (held-out phat; SE over 1-Mb blocks in notes/{OT}_caps.tsv)\n\n")
    fh.write("| group | n | " + " | ".join(NAME[m] for m in M) + " | max SE |\n|---|---|" + "---|" * (len(M) + 1) + "\n")
    for r in w.iter_rows(named=True):
        mx = max(s.filter(pl.col("group") == r["group"]).row(0)[1:])
        fh.write(f"| {r['group']} | {r['n']:,} | " + " | ".join(f"{r[NAME[m]]:+.4f}" for m in M) + f" | {mx:.4f} |\n")
print(open(f"notes/{OT}_caps.md").read())
