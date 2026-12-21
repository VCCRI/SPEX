"""Held-out per-term table on N1. Nested sequence C0 -> V1ss and baselines vs V1ss.
Per-site differences in llobs (singleton | observed) and ll3 (three outcomes) per fold, SE over 1-Mb blocks as evaluate.py compare.
Writes notes/q54_term_table.md and figures_paper/q54_term_table.tsv."""
import glob
import math
import os

import numpy as np
import polars as pl

os.chdir(os.path.dirname(os.path.abspath(__file__)))
DIRS = {m: "work/eval" for m in ("C0", "C1", "C2", "C3", "C5", "C5i", "IMAPS", "IMAPS_ins", "G2")}
DIRS |= {m: "work/eval_r" for m in ("C8", "C10B", "C10noB", "C11", "V1ss", "G5")}
CHAIN = [("C0", "C1", "5-mer and 7-mer context, CpG island, coverage (B)"),
         ("C1", "C2", "regional rate: replication timing, recombination, GC, H3K9me3, DNase, telomere distance"),
         ("C2", "C3", "neighbouring SNV (A, B); B-statistic, recombination, technical (B)"),
         ("C3", "C5", "transposable elements, ancestral-allele call, low complexity, testis expression (A); methylation, island (B)"),
         ("C5", "C5i", "CpG methylation x island x ancestral (cpgmc, A and B)"),
         ("C5i", "C8", "3-mer context in layer B"),
         ("C8", "C10B", "- neighbouring SNV; + exon distance, CpG accessibility, TSS distance (A)"),
         ("C10B", "C10noB", "- B-statistic (B)"),
         ("C10noB", "C11", "gene state x class (A, B), testis expression (B)"),
         ("C11", "V1ss", "strand at same-strand multi-gene positions, refit; de novo offsets (none on N1)")]
BASE = [("V1ss", "C0", "3-mer x methylation outcome table (MAPS / CAPS 2024 style, fitted on N1)"),
        ("V1ss", "IMAPS", "iMAPS-style (imaps_exact refitted on the other chromosome parity)"),
        ("V1ss", "IMAPS_ins", "iMAPS-style, released fit (in-sample)"),
        ("V1ss", "G2", "LightGBM, C4 features"), ("V1ss", "G5", "LightGBM, C5 features")]
LL = {}


def ll(m):
    if m not in LL:
        p = sorted(glob.glob(f"{DIRS[m]}/{m}/ll_chr*.parquet"))
        assert len(p) == 22, m
        LL[m] = pl.concat([pl.read_parquet(x) for x in p], how="vertical_relaxed").group_by("fold", "block").agg(pl.col("nobs", "n3", "llobs", "ll3").sum())
    return LL[m]


def cmp(a, b):
    j = ll(a).join(ll(b), on=["fold", "block"], suffix="_b")
    assert j.height == ll(a).height == ll(b).height
    r = {}
    for col, nc in (("llobs", "nobs"), ("ll3", "n3")):
        if j[nc].sum() == 0 or j[nc + "_b"].sum() == 0:
            continue
        assert (j[nc] == j[nc + "_b"]).all()
        for f in (0, 1):
            g = j.filter(pl.col("fold") == f)
            D, n = (g[col + "_b"] - g[col]).to_numpy(), g[nc].to_numpy().astype(float)
            d = D.sum() / n.sum()
            se = math.sqrt(np.sum((D - n * d) ** 2) * len(D) / (len(D) - 1)) / n.sum()
            r[f"{col}_{f}"], r[f"z_{col}_{f}"] = d, d / se
    return r


rows = []
for kind, L in (("nested", CHAIN), ("baseline minus V1ss", BASE)):
    for a, b, lab in L:
        rows.append({"kind": kind, "from": a, "to": b, "term": lab, **cmp(a, b)})
t = pl.DataFrame(rows)
os.makedirs("figures_paper", exist_ok=True)
t.write_csv("figures_paper/q54_term_table.tsv", separator="\t")


def f(r, c):
    return "" if r.get(c) is None else f"{r[c] * 1e5:+.1f} ({r['z_' + c]:.0f})"


L = ["# q54 per-term held-out table (B4)", "", "Script term_table.py. Held-out N1 rows (159.8 M / 154.3 M observed SNVs, 2.33 G / 2.27 G possible "
     "sites per fold). Each row: model 'to' minus model 'from', per site x 1e5, z from 1-Mb block SE in brackets. llobs = singleton | observed; "
     "ll3 = three-outcome (unobserved, singleton, AC >= 2). "
     "Baseline rows: baseline minus V1ss (negative = V1ss better).", "",
     "| kind | from | to | term | llobs f0 | llobs f1 | ll3 f0 | ll3 f1 |", "|---|---|---|---|---|---|---|---|"]
L += [f"| {r['kind']} | {r['from']} | {r['to']} | {r['term']} | {f(r, 'llobs_0')} | {f(r, 'llobs_1')} | {f(r, 'll3_0')} | {f(r, 'll3_1')} |"
      for r in t.to_dicts()]
open("notes/q54_term_table.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
