"""Held-out CAPS of neutral (N1) SNVs under SPEX and the refitted MAPS-, CAPS-2024- and iMAPS-style models, by change class x
transcription strand (single-gene positions) and, for CpG transitions, by CpG island x gnomAD methylation score; all rows and
filter-passing rows (ie == 2). SNVs scored by all four models only.
Rows: observed SNVs with held-out SPEX probabilities, row-aligned with the held-out observed rows of the feature tables (sub6, methx, cgi6, gstate);
baselines from phat_base.
SE: binomial SE of the original method, as caps_models_final.py. Writes strand_models.tsv (table, group, rows, model, n, caps, se)."""
import numpy as np
import polars as pl

R = "/g/data/jb96/steve/CAPS_extensions_2026"
W = f"{R}/mutability_design/work"
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
M = {"V1": "phat_v1", "MAPS-style": "phat_maps", "CAPS-2024-style": "phat_caps24", "iMAPS-style": "phat_imaps"}
CLS = ["C>A", "C>G", "C>T non-CpG", "A>T", "A>G", "A>C", "CpG C>T"]

aggs = []
for c in range(1, 23):
    e = pl.read_parquet(f"{W}/export_v1ss/chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "n1", "ie", "single", "phat_v1ss"]).rename({"phat_v1ss": "phat_v1"})
    f = pl.read_parquet(f"{W}/featr/chr{c}.parquet", columns=["pos", "outcome", "fold", "sub6", "methx", "cgi6"])
    f = f.hstack(pl.read_parquet(f"{W}/featr_x/chr{c}.parquet", columns=["gstate"])).filter((pl.col("outcome") > 0) & (pl.col("fold") == c % 2))
    assert f.height == e.height and (f["pos"] == e["pos"]).all(), c
    e = e.hstack(f.select("sub6", "methx", "cgi6", "gstate")).filter(pl.col("n1") == 1)
    b = (pl.read_parquet(f"{R}/imaps_exact/run/baselines/phat_base_chr{c}.parquet",
                         columns=["pos", "ref_g", "alt_g", "phat_caps24", "phat_maps", "phat_imaps"])
         .with_columns(pl.col("ref_g").replace_strict(CODE).cast(pl.Int8), pl.col("alt_g").replace_strict(CODE).cast(pl.Int8)))
    n0 = e.height
    d = e.join(b, on=["pos", "ref_g", "alt_g"], how="left")
    assert d.height == n0, c
    d = d.with_columns(pl.col(list(M.values())).cast(pl.Float64).fill_nan(None)).drop_nulls(list(M.values()))
    cpgti = (pl.col("methx") < 51) & (pl.col("methx") % 3 == 2)
    meth = pl.col("methx") // 3
    d = d.with_columns(pl.when(cpgti).then(6).otherwise(pl.col("sub6")).alias("cls7"), (pl.col("cgi6") // 12).alias("cgi"),
                       pl.when(~cpgti).then(None).when(meth == 16).then(pl.lit("no score")).when(meth == 0).then(pl.lit("0"))
                       .when(meth <= 5).then(pl.lit("1-5")).otherwise(pl.lit("6+")).alias("meth"))
    for rows, flt in (("all", pl.lit(True)), ("pass", pl.col("ie") == 2)):
        aggs.append(d.filter(flt).group_by("gstate", "cls7", "cgi", "meth").agg(
            pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
            *[pl.col(v).sum().alias(m) for m, v in M.items()], *[(pl.col(v) * (1 - pl.col(v))).sum().alias(m + "_pq") for m, v in M.items()])
            .with_columns(pl.lit(rows).alias("rows")))
    print("chr", c, n0, "scored by all", d.height, flush=True)
a = pl.concat(aggs)


def caps(k):
    n = k["n"].sum()
    if n == 0:
        return []
    o = k["O"].sum() / n
    return [{"model": m, "n": n, "caps": (k["O"].sum() - k[m].sum()) / n,
             "se": float(np.sqrt(n * o * (1 - o) + k[m + "_pq"].sum()) / n)} for m in M]


out = []
for rows in ("all", "pass"):
    r = a.filter(pl.col("rows") == rows)
    for k, lab in enumerate(CLS):
        for st, sv in (("coding", 1), ("template", 2)):
            out += [{"table": "strand", "group": f"{lab}, {st} strand", "rows": rows, **x}
                    for x in caps(r.filter((pl.col("cls7") == k) & (pl.col("gstate") == sv)))]
    for cg, cl in ((1, "CpG island"), (0, "outside islands")):
        for lv in ("0", "1-5", "6+"):
            out += [{"table": "cpg", "group": f"{cl}, methylation {lv}", "rows": rows, **x}
                    for x in caps(r.filter((pl.col("cls7") == 6) & (pl.col("cgi") == cg) & (pl.col("meth") == lv)))]
t = pl.DataFrame(out)
t.write_csv("strand_models.tsv", separator="\t")
with pl.Config(tbl_rows=300, float_precision=4, fmt_str_lengths=40):
    print(t.filter(pl.col("rows") == "pass").pivot(on="model", index=["table", "group"], values="caps"))
