"""CAPS of 5' UTR SNVs (and 3' UTR and synonymous for comparison) under SPEX (held-out phat) and C11, split by CpG island,
theta class (CpG transition / other transition / transversion), filter status, median coverage bin, GC decile and TSS-distance bin.
Groups as caps_models_final.py: cls == 4 with canonical worst_csq 5_prime_UTR_variant / 3_prime_UTR_variant; synonymous by worst_csq.
Inputs: per-chromosome tables of all sites (outcome, held-out phat) row-aligned with the covariate tables;
observed SNVs (cls, ie, single, phat_c11); gnomAD v4.1 base table worst_csq. Writes utr5_caps.tsv."""
import sys
import polars as pl

sys.path.insert(0, "/g/data/jb96/steve/CAPS_extensions_2026/mutability_design")
from build_sites import BASE

W = "/g/data/jb96/steve/CAPS_extensions_2026/mutability_design/work"
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
GROUP = {"5_prime_UTR_variant": "5' UTR", "3_prime_UTR_variant": "3' UTR", "synonymous_variant": "synonymous"}
SPLITS = {"all": [], "island": ["island"], "tcls": ["tcls"], "island x tcls": ["island", "tcls"], "pass": ["pass"],
          "pass x island x tcls": ["pass", "island", "tcls"], "covb": ["covb"], "gc": ["gc"], "tss": ["tss"],
          "pass x covb": ["pass", "covb"]}

parts = []
for c in range(1, 23):
    a = (pl.scan_parquet(f"{W}/v1fine/chr{c}.parquet").select("pos", "alt_g", "outcome", "phat_ho").with_row_index("i")
         .filter(pl.col("outcome") > 0).collect(engine="streaming"))
    s = pl.read_parquet(f"{W}/v1ss/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_ho"])
    assert s.height == a.height and (s["pos"] == a["pos"]).all() and (s["alt_g"] == a["alt_g"]).all(), c
    a = a.with_columns(s["phat_ho"])
    f = (pl.scan_parquet(f"{W}/feat11/chr{c}.parquet").select("pos", "outcome", "cgi6", "tcls", "covb", "gc6", "tss6").with_row_index("i")
         .filter(pl.col("outcome") > 0).collect(engine="streaming"))
    assert a.height == f.height and (a["i"] == f["i"]).all() and (a["pos"] == f["pos"]).all(), c
    a = pl.concat([a.drop("i", "outcome"), f.drop("i", "pos", "outcome")], how="horizontal")
    e = pl.read_parquet(f"{W}/export_v1ss/chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "cls", "ie", "single"])
    x = pl.read_parquet(f"{W}/q50/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_c11"])
    assert x.select("pos", "alt_g").equals(e.select("pos", "alt_g")), c
    e = e.with_columns(x["phat_c11"])
    v = (pl.scan_parquet(BASE).select("locus", "alleles", "worst_csq")
         .filter(pl.col("locus").str.starts_with(f"chr{c}:") & pl.col("worst_csq").is_in(list(GROUP)))
         .with_columns(pl.col("locus").str.split(":").list.get(1).cast(pl.Int32).alias("pos"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 1).replace_strict(CODE, default=None).cast(pl.Int8).alias("ref_g"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 2).replace_strict(CODE, default=None).cast(pl.Int8).alias("alt_g"))
         .drop_nulls(["ref_g", "alt_g"]).select("pos", "ref_g", "alt_g", "worst_csq").unique(["pos", "ref_g", "alt_g"], keep="first")
         .collect(engine="streaming"))
    d = e.join(v, on=["pos", "ref_g", "alt_g"], how="inner")
    d = d.filter(((pl.col("cls") == 4) & pl.col("worst_csq").is_in(["5_prime_UTR_variant", "3_prime_UTR_variant"]))
                 | ((pl.col("cls") != 4) & (pl.col("worst_csq") == "synonymous_variant")))
    n0 = d.height
    d = d.join(a, on=["pos", "alt_g"], how="left").with_columns(pl.col("phat_ho", "phat_c11").fill_nan(None))
    assert d.height == n0 and d["phat_ho"].null_count() == 0 and d["phat_c11"].null_count() == 0, c
    parts.append(d.select(pl.col("worst_csq").replace_strict(GROUP).alias("group"), (pl.col("ie") == 2).alias("pass"),
                          (pl.col("cgi6") // 12).alias("island"), "tcls", "covb", (pl.col("gc6") // 6).alias("gc"),
                          (pl.col("tss6") // 6).alias("tss"), "single", "phat_ho", "phat_c11"))
    print("chr", c, d.height, flush=True)
d = pl.concat(parts)
out = []
for name, keys in SPLITS.items():
    t = (d.group_by(["group", *keys]).agg(pl.len().alias("n"), pl.col("single").cast(pl.Float64).mean().alias("obs"),
                                          (pl.col("single").cast(pl.Float64) - pl.col("phat_ho")).mean().alias("caps_spex"),
                                          (pl.col("single").cast(pl.Float64) - pl.col("phat_c11")).mean().alias("caps_c11"))
         .with_columns(pl.lit(name).alias("split"), pl.concat_str([pl.lit(""), *[pl.lit(f"{k}=") + pl.col(k).cast(pl.String) + pl.lit(" ") for k in keys]]).alias("level"))
         .select("split", "group", "level", "n", "obs", "caps_spex", "caps_c11").sort("group", "level"))
    out.append(t)
t = pl.concat(out)
t.write_csv("utr5_caps.tsv", separator="\t")
with pl.Config(tbl_rows=300, float_precision=4, fmt_str_lengths=40):
    print(t)
