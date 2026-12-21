"""CAPS by variant class under SPEX and the MAPS-, CAPS-2024- and iMAPS-style baselines, on observed SNVs scored by all of them,
with exonic sites without a coding or splice consequence split by canonical worst_csq into 5' UTR, 3' UTR, non-coding RNA exon and other;
all rows and filter-passing rows (ie == 2).
Inputs: the per-SNV class table (class, N1 flag, ie, singleton, block), the held-out SPEX probabilities, the baseline probabilities, and the
gnomAD v4.1 base table worst_csq (any filter status, so 'all' rows keep filter-failing coding SNVs).
SE: binomial SE of the original method and the 1 Mb block-clustered SE.
iMAPS-style is also reported on the SNVs its own exclusions keep ("iMAPS-style, own exclusions": Findlay variant filters, not A>G/T>C,
not in a CpG island). SPEX is also reported on the same subset ("V1, iMAPS exclusions").
Writes caps_models_final_x.tsv (group, rows, model, n, caps, se, se_block)."""
import sys
import numpy as np
import polars as pl

sys.path.insert(0, "/g/data/jb96/steve/CAPS_extensions_2026/mutability_design")
from build_sites import BASE

R = "/g/data/jb96/steve/CAPS_extensions_2026"
W = f"{R}/mutability_design/work"
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
M = {"V1": "phat_v1", "MAPS-style": "phat_maps", "CAPS-2024-style": "phat_caps24", "iMAPS-style": "phat_imaps"}
CSQ = {"synonymous": ["synonymous_variant"], "missense": ["missense_variant"], "stop gained": ["stop_gained"],
       "essential splice": ["splice_donor_variant", "splice_acceptor_variant"]}

aggs = []
for c in range(1, 23):
    e = pl.read_parquet(f"{W}/export_v1ss/chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "cls", "n1", "ie", "single", "block"])
    x = pl.read_parquet(f"{W}/v1ss/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_ho"]).rename({"phat_ho": "phat_v1"})
    assert x.height == e.height and (x["pos"] == e["pos"]).all() and (x["alt_g"] == e["alt_g"]).all(), c
    e = e.with_columns(x.drop("pos", "alt_g"))
    b = (pl.read_parquet(f"{R}/imaps_exact/run/baselines/phat_base_chr{c}.parquet",
                         columns=["pos", "ref_g", "alt_g", "phat_caps24", "phat_maps", "phat_imaps"])
         .with_columns(pl.col("ref_g").replace_strict(CODE).cast(pl.Int8), pl.col("alt_g").replace_strict(CODE).cast(pl.Int8)))
    v = (pl.scan_parquet(BASE).select("locus", "alleles", "worst_csq")
         .filter(pl.col("locus").str.starts_with(f"chr{c}:"))
         .with_columns(pl.col("locus").str.split(":").list.get(1).cast(pl.Int32).alias("pos"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 1).replace_strict(CODE, default=None).cast(pl.Int8).alias("ref_g"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 2).replace_strict(CODE, default=None).cast(pl.Int8).alias("alt_g"))
         .drop_nulls(["ref_g", "alt_g"]).select("pos", "ref_g", "alt_g", "worst_csq").unique(["pos", "ref_g", "alt_g"], keep="first", maintain_order=True)
         .collect(engine="streaming"))
    xt = (pl.read_parquet(f"{R}/imaps_exact/run/full/ext/chr{c}.parquet", columns=["pos", "alt", "island", "ag", "lcr", "gapc", "coverage", "nwin", "anc_ok"])
          .select("pos", pl.col("alt").replace_strict(CODE).cast(pl.Int8).alias("alt_f"),
                  (~pl.col("lcr") & ~pl.col("gapc") & pl.col("coverage").is_between(25, 42) & ~pl.col("nwin") & pl.col("anc_ok") & ~pl.col("island") & ~pl.col("ag")).alias("imaps_ok")))
    e = e.with_columns(pl.when(pl.col("ref_g") >= 2).then(3 - pl.col("alt_g")).otherwise(pl.col("alt_g")).cast(pl.Int8).alias("alt_f"))
    d = e.join(b, on=["pos", "ref_g", "alt_g"], how="left").join(v, on=["pos", "ref_g", "alt_g"], how="left").join(xt, on=["pos", "alt_f"], how="left").with_columns(pl.col("imaps_ok").fill_null(False))
    assert d.height == e.height, c
    d = d.with_columns(pl.col(list(M.values())).fill_nan(None)).drop_nulls(list(M.values()))
    print("chr", c, e.height, "scored by all", d.height, flush=True)
    grp = pl.lit(None, dtype=pl.String)
    for g, cs in CSQ.items():
        grp = pl.when(pl.col("worst_csq").is_in(cs)).then(pl.lit(g)).otherwise(grp)
    grp = (pl.when((pl.col("cls") == 5) & (pl.col("n1") == 1)).then(pl.lit("deep intronic (N1)"))
           .when((pl.col("cls") == 0) & (pl.col("n1") == 1)).then(pl.lit("intergenic (N1)"))
           .when((pl.col("cls") == 4) & (pl.col("worst_csq") == "5_prime_UTR_variant")).then(pl.lit("5' UTR"))
           .when((pl.col("cls") == 4) & (pl.col("worst_csq") == "3_prime_UTR_variant")).then(pl.lit("3' UTR"))
           .when((pl.col("cls") == 4) & (pl.col("worst_csq") == "non_coding_transcript_exon_variant")).then(pl.lit("non-coding RNA exon"))
           .when(pl.col("cls") == 4).then(pl.lit("other non-coding exon")).otherwise(grp))
    d = d.with_columns(grp.alias("group")).drop_nulls("group")
    for rows, f in (("all", pl.lit(True)), ("pass", pl.col("ie") == 2)):
        aggs.append(d.filter(f).group_by("group", "block").agg(
            pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
            *[pl.col(col).cast(pl.Float64).sum().alias(m) for m, col in M.items()],
            *[(pl.col(col).cast(pl.Float64) * (1 - pl.col(col).cast(pl.Float64))).sum().alias(m + "_pq") for m, col in M.items()],
            pl.col("imaps_ok").cast(pl.Int64).sum().alias("n_x"), pl.col("single").cast(pl.Int64).filter(pl.col("imaps_ok")).sum().alias("O_x"),
            *[pl.col(col).cast(pl.Float64).filter(pl.col("imaps_ok")).sum().alias("E_x" + col) for col in ("phat_imaps", "phat_v1")],
            *[(pl.col(col).cast(pl.Float64) * (1 - pl.col(col).cast(pl.Float64))).filter(pl.col("imaps_ok")).sum().alias("pq_x" + col) for col in ("phat_imaps", "phat_v1")])
            .with_columns(pl.lit(rows).alias("rows"), pl.lit(c).alias("chrom")))
a = pl.concat(aggs)
out = []
for (g, rows), k in a.group_by(["group", "rows"]):
    n = k["n"].sum()
    o = k["O"].sum() / n
    for m in M:
        dd = (k["O"] - k[m]).to_numpy()
        caps = dd.sum() / n
        u = (dd - k["n"].to_numpy() * caps) / n
        out.append({"group": g, "rows": rows, "model": m, "n": n, "caps": caps,
                    "se": float(np.sqrt(n * o * (1 - o) + k[m + "_pq"].sum()) / n),
                    "se_block": float(np.sqrt(len(u) / (len(u) - 1) * (u ** 2).sum()))})
    nx = k["n_x"].sum()
    for col, lab in (("phat_imaps", "iMAPS-style, own exclusions"), ("phat_v1", "V1, iMAPS exclusions")):
        if nx > 0:
            ox = k["O_x"].sum() / nx
            dd = (k["O_x"] - k["E_x" + col]).to_numpy()
            caps = dd.sum() / nx
            u = (dd - k["n_x"].to_numpy() * caps) / nx
            out.append({"group": g, "rows": rows, "model": lab, "n": nx, "caps": caps,
                        "se": float(np.sqrt(nx * ox * (1 - ox) + k["pq_x" + col].sum()) / nx),
                        "se_block": float(np.sqrt(len(u) / (len(u) - 1) * (u ** 2).sum()))})
t = pl.DataFrame(out).sort("rows", "group", "model")
t.write_csv("caps_models_final_x.tsv", separator="\t")
with pl.Config(tbl_rows=100, float_precision=4):
    print(t)
