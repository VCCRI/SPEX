#!/usr/bin/env python3
"""CAPS on the classes iMAPS excludes, C10noB held out, with phat_v2 (released, and parity refit held out).
Rows: work/export_q30 (every observed autosomal SNV, held-out phat), row-aligned with the held-out observed rows of work/featr
(sub6, methx, cgi6) and work/featr_x (gstate), and with work/annot_q29 (reg). SE: ratio-mean cluster SE over 1-Mb blocks;
template - coding gaps use the paired block influence. Writes notes/strand_caps.tsv and notes/strand_caps.md.
  1. N1, single-gene positions: CAPS by change class (named base on the strand given) x strand, and template - coding.
  2. N1 CpG transitions: CpG island in / out x gnomAD methylation score (0, 1-5, 6+, no score).
  3. All observed SNVs in MANE 5' UTR and promoter (TSS +-1 kb): iMAPS-excluded part (A>G/T>C or CpG island) vs the rest.
"""
import os
import sys

import numpy as np
import polars as pl

os.chdir(os.path.dirname(os.path.abspath(__file__)))
M = {"C10noB": "phat_c10nob", "phat_v2": "phat_ie", "phat_v2 refit": "phat_ie_ho"}
EXTRA = {"q31": ("work/export_q31", {"C11": "phat_c11"}),
         "v5": ("work/export_v5", {"V5": "phat_v5"}), "v1": ("work/export_v1", {"V1": "phat_v1"}), "v1ss": ("work/export_v1ss", {"V1ss": "phat_v1ss"}), "v6": ("work/export_v6", {"V6a": "phat_c11syna", "V6b": "phat_c11synb"}),
         "rl": ("work/export_rl", {"V1ss": "phat_v1ss", "RL-MAPS": "phat_rla", "RL-MAPS-bin": "phat_rlab", "RL-SPEX": "phat_rlb", "RL-SPEX-slope": "phat_rlbs"})}.get(sys.argv[1] if len(sys.argv) > 1 else "", None)
SUF = f"_{sys.argv[1]}" if EXTRA else ""
M |= EXTRA[1] if EXTRA else {}
SS = SUF == "_v1ss"   # add V1 and the same-strand multi-gene rows (gstate 3 in featr_x, 1 / 2 in feat11ss_x)
if SS:
    M |= {"V1": "phat_v1"}
OURS = [m for m in M if not m.startswith("phat_v2")]
CLS = ["C>A", "C>G", "C>T non-CpG", "A>T", "A>G", "A>C", "CpG C>T"]
parts = []
for c in range(1, 23):
    e = pl.read_parquet(f"work/export_q30/chr{c}.parquet", columns=["pos", "n1", "ie", "single", "block", *[v for k, v in M.items() if (not EXTRA or k not in EXTRA[1]) and not (SS and k == "V1")]])
    if EXTRA:   # same rows as export_q30 (same feature rows and filter); checked by pos
        x = pl.read_parquet(f"{EXTRA[0]}/chr{c}.parquet", columns=["pos", *EXTRA[1].values()])
        assert x.height == e.height and (x["pos"] == e["pos"]).all(), c
        e = e.hstack(x.drop("pos"))
    if SS:
        x = pl.read_parquet(f"work/export_v1/chr{c}.parquet", columns=["pos", "phat_v1"])
        assert x.height == e.height and (x["pos"] == e["pos"]).all(), c
        e = e.hstack(x.drop("pos"))
    f = pl.read_parquet(f"work/featr/chr{c}.parquet", columns=["pos", "outcome", "fold", "sub6", "methx", "cgi6"])
    x = pl.read_parquet(f"work/featr_x/chr{c}.parquet", columns=["gstate"])
    if SS:
        x = x.hstack(pl.read_parquet(f"work/feat11ss_x/chr{c}.parquet", columns=["gstate"]).rename({"gstate": "gss"}))
    else:
        x = x.with_columns(pl.col("gstate").alias("gss"))
    f = f.hstack(x).filter((pl.col("outcome") > 0) & (pl.col("fold") == c % 2))
    a = pl.read_parquet(f"work/annot_q29/chr{c}.parquet", columns=["pos", "reg"])
    assert f.height == e.height == a.height and (f["pos"] == e["pos"]).all() and (a["pos"] == e["pos"]).all(), c
    cpg = (pl.col("methx") < 51)
    meth = (pl.col("methx") // 3)
    d = e.with_columns(f["sub6"], f["methx"], f["cgi6"], f["gstate"], f["gss"], a["reg"]).with_columns(
        pl.when(cpg & (pl.col("methx") % 3 == 2)).then(6).otherwise(pl.col("sub6")).alias("cls7"),
        (pl.col("cgi6") // 12).alias("cgi"),
        pl.when(~(cpg & (pl.col("methx") % 3 == 2))).then(None).when(meth == 16).then(pl.lit("no score"))
          .when(meth == 0).then(pl.lit("0")).when(meth <= 5).then(pl.lit("1-5")).otherwise(pl.lit("6+")).alias("meth"),
        pl.when((pl.col("reg") & 1) > 0).then(pl.lit("5' UTR")).when((pl.col("reg") & 4) > 0).then(pl.lit("promoter"))
          .otherwise(None).alias("region"),
        (pl.col("ie") > 0).alias("has_ie"), pl.lit(c, pl.Int8).alias("chrom"))
    d = d.with_columns(((pl.col("sub6") == 4) | (pl.col("cgi") == 1)).alias("excl"))
    parts.append(d.group_by("n1", "gstate", "gss", "cls7", "cgi", "meth", "region", "excl", "chrom", "block").agg(
        pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
        pl.col("has_ie").sum().alias("n_ie"), pl.col("single").filter(pl.col("has_ie")).cast(pl.Int64).sum().alias("O_ie"),
        *[pl.col(v).cast(pl.Float64).fill_nan(None).sum().alias(f"E_{v}") for v in M.values()]))
    print("chr", c, e.height, flush=True)
g = pl.concat(parts)
g.write_parquet(f"work/strand_caps_sums{SUF}.parquet")


def infl(sub, m):
    col = M[m]
    nn, oo = ("n", "O") if m in OURS else ("n_ie", "O_ie")
    k = sub.group_by("chrom", "block").agg(pl.col(nn).sum().alias("n"), pl.col(oo).sum().alias("O"), pl.col(f"E_{col}").sum().alias("E"))
    n = k["n"].sum()
    dd = (k["O"] - k["E"]).to_numpy()
    b = dd.sum() / n
    return n, b, k.select("chrom", "block").with_columns(pl.Series("u", (dd - k["n"].to_numpy() * b) / n))


def se(u):
    return float(np.sqrt(len(u) / (len(u) - 1) * (u ** 2).sum()))


rows = []
n1 = g.filter(pl.col("n1") == 1)
for k, lab in enumerate(CLS):
    for m in M:
        r = {}
        for st, sv in (("coding", 1), ("template", 2)):
            n, b, u = infl(n1.filter((pl.col("cls7") == k) & (pl.col("gstate") == sv)), m)
            r[st] = (n, b, u)
            rows.append({"table": "1 N1 strand", "group": f"{lab}, {st} strand", "model": m, "n": n, "caps": b, "se": se(u["u"].to_numpy())})
        j = r["template"][2].join(r["coding"][2], on=["chrom", "block"], how="full", coalesce=True).fill_null(0)
        rows.append({"table": "1 N1 strand", "group": f"{lab}, template - coding", "model": m, "n": r["template"][0],
                     "caps": r["template"][1] - r["coding"][1], "se": se((j["u"] - j["u_right"]).to_numpy())})
if SS:
    for k, lab in enumerate(CLS):
        for m in M:
            r = {}
            for st, sv in (("coding", 1), ("template", 2)):
                n, b, u = infl(n1.filter((pl.col("cls7") == k) & (pl.col("gstate") == 3) & (pl.col("gss") == sv)), m)
                r[st] = (n, b, u)
                rows.append({"table": "1b N1 strand, same-strand multi-gene", "group": f"{lab}, {st} strand", "model": m, "n": n, "caps": b, "se": se(u["u"].to_numpy())})
            j = r["template"][2].join(r["coding"][2], on=["chrom", "block"], how="full", coalesce=True).fill_null(0)
            rows.append({"table": "1b N1 strand, same-strand multi-gene", "group": f"{lab}, template - coding", "model": m, "n": r["template"][0],
                         "caps": r["template"][1] - r["coding"][1], "se": se((j["u"] - j["u_right"]).to_numpy())})
for cg, cl in ((1, "CpG island"), (0, "outside islands")):
    for lv in ("0", "1-5", "6+", "no score"):
        for m in M:
            n, b, u = infl(n1.filter((pl.col("cls7") == 6) & (pl.col("cgi") == cg) & (pl.col("meth") == lv)), m)
            rows.append({"table": "2 N1 CpG C>T", "group": f"{cl}, methylation {lv}", "model": m, "n": n, "caps": b, "se": se(u["u"].to_numpy())})
for reg in ("5' UTR", "promoter"):
    for ex, el in ((True, "iMAPS-excluded (A>G/T>C or CpG island)"), (False, "rest")):
        for m in M:
            n, b, u = infl(g.filter((pl.col("region") == reg) & (pl.col("excl") == ex)), m)
            rows.append({"table": "3 UTR / promoter", "group": f"{reg}, {el}", "model": m, "n": n, "caps": b, "se": se(u["u"].to_numpy())})
t = pl.DataFrame(rows)
t.write_csv(f"notes/strand_caps{SUF}.tsv", separator="\t")
w = t.pivot(on="model", index=["table", "group"], values=["caps", "se", "n"])
L = ["# CAPS on iMAPS-excluded classes (held out; SE 1-Mb blocks; strand_caps.py)", "",
     "Strand: 'C>T, coding strand' = the C of the C:G pair is on the gene's coding (sense) strand; 'A>G, template strand' = the A of the",
     "A:T pair is on the template strand (= T>C read on the coding strand). Single-gene N1 positions only (table 1b, v1ss: N1 positions in >= 2 genes all on one strand). phat_v2 = released fit (in-sample),",
     "phat_v2 refit = parity refit held out; both only on rows phat_v2 scores (n shown for C10noB).", ""]
for tab, sub in w.group_by("table", maintain_order=True):
    L += [f"## {tab[0]}", "", "| group | n | " + " | ".join(M) + " |", "|---|---|" + "---|" * len(M)]
    for r in sub.iter_rows(named=True):
        if not r["n_C10noB"]:
            continue
        L.append(f"| {r['group']} | {r['n_C10noB']:,} | " + " | ".join(f"{r['caps_' + m]:+.4f} ({r['se_' + m]:.4f})" for m in M) + " |")
    L.append("")
open(f"notes/strand_caps{SUF}.md", "w").write("\n".join(L))
print("\n".join(L))
