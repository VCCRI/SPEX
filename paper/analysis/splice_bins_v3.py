"""CAPS by position around MANE Select internal splice sites, out to 200 intronic bases. Per transcript-strand change, SpliceAI
reference score class of the site and SpliceAI class of the SNV, under SPEX (held out), iMAPS-, CAPS-2024- and MAPS-style baselines and C11. Windows: donor = exonic -10..-1 and
intronic +1..+200; acceptor = intronic -200..-1 and exonic +1..+10. Intronic positions go to the nearer splice site of their intron
(ties to the donor); positions labelled differently by two windows are dropped. Site reference scores: SpliceAI on the unpadded
reference at MANE sites (donor POS = last exonic base, acceptor POS = first exonic base); rs = hi (>= 0.8), lo (< 0.8) or na. SNV
SpliceAI class sai = max raw (unmasked) delta of ag, al, dg, dl: 0 (< 0.01), 1 (0.01-0.05), 2 (0.05-0.2), 3 (>= 0.2), -1 (not scored).
imaps_ok = SNV kept by iMAPS's own exclusions (Findlay variant filters, not A>G/T>C, not in a CpG island). nonsyn = gnomAD VEP
most severe consequence on the MANE transcript is missense, stop gained, stop lost or start lost (Lord et al. 2019 dropped these from their
splice positions; filter_ExAC_CQs.py / get_input_files_for_MAPS_5tag_ExAC_redo.py in github.com/JLord86/DDD_Splicing). Rows: every observed autosomal SNV, pass =
ie == 2. Writes splice_bins_v3.tsv: per site, offset, ref_t, alt_t (A0 C1 G2 T3 on the transcript strand), pass, rs, sai, imaps_ok, nonsyn and model: n, O,
E = sum phat, V = sum phat(1 - phat)."""
import gzip
import re

import polars as pl

R = "/g/data/jb96/steve/CAPS_extensions_2026"
GTF = f"{R}/mutability_design/data/dl/gencode.v49.annotation.gtf.gz"
SITES = "/g/data/jb96/steve/spliceai_patch/rse/annotated_sites_only/genome_wide_annotated_sites_scores.txt"
SC = f"{R}/benchmark/work/gnomad41_splicing_meta_sai2_sq.parquet"
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
M = {"SPEX": "phat_v1", "iMAPS-style": "phat_imaps", "CAPS-2024-style": "phat_caps24", "MAPS-style": "phat_maps", "C11": "phat_c11"}
EXW, INW = 10, 200

ex = {}
with gzip.open(GTF, "rt") as fh:
    for line in fh:
        if "MANE_Select" not in line:
            continue
        f = line.split("\t")
        if f[2] != "exon" or not re.fullmatch(r"chr\d+", f[0]):
            continue
        t = re.search(r"transcript_id \"([^\"]+)", f[8]).group(1)
        ex.setdefault((f[0], t, f[6]), []).append((int(f[3]), int(f[4])))

S = (pl.read_csv(SITES, separator="\t", schema_overrides={"CHROM": pl.Utf8})
     .filter(pl.col("SOURCE") == "mane")
     .select(("chr" + pl.col("CHROM")).alias("chrom"), pl.col("POS").cast(pl.Int32).alias("site_pos"), pl.col("SITE_TYPE").alias("site"),
             pl.col("SCORE").alias("rs_score"))
     .group_by("chrom", "site_pos", "site").agg(pl.col("rs_score").max()))


def windows(chrom):
    """Window positions of one chromosome with site, offset, site_pos, strand and site reference score class."""
    win = {}
    for (c, t, s), e in ex.items():
        if c != chrom:
            continue
        e.sort()
        for (a1, e1), (s2, b2) in zip(e[:-1], e[1:]):   # intron e1+1 .. s2-1; plus strand: donor at e1, acceptor at s2; minus: donor at s2, acceptor at e1
            lab = {}
            for p in range(max(e1 - EXW + 1, a1), e1 + 1):
                lab[p] = ("donor", p - e1 - 1, e1) if s == "+" else ("acceptor", e1 - p + 1, e1)
            for p in range(s2, min(s2 + EXW - 1, b2) + 1):
                lab[p] = ("acceptor", p - s2 + 1, s2) if s == "+" else ("donor", -(p - s2 + 1), s2)
            for p in list(range(e1 + 1, min(e1 + INW, s2 - 1) + 1)) + list(range(max(s2 - INW, e1 + 1), s2)):
                dl, dr = p - e1, s2 - p   # intronic distance from the left and right exon
                dd, da = (dl, dr) if s == "+" else (dr, dl)
                if dd <= da:
                    lab[p] = ("donor", dd, e1 if s == "+" else s2)
                else:
                    lab[p] = ("acceptor", -da, s2 if s == "+" else e1)
            for p, v in lab.items():
                key = (c, p)
                v = (*v, s)
                win[key] = None if key in win and win[key] != v else v
    rows = [(c, p, *v) for (c, p), v in win.items() if v is not None]
    W = pl.DataFrame(rows, schema=["chrom", "pos", "site", "offset", "site_pos", "strand"], orient="row").with_columns(
        pl.col("pos").cast(pl.Int32), pl.col("site_pos").cast(pl.Int32))
    print("window positions", W.height, "dropped (conflicting labels)", sum(v is None for v in win.values()), flush=True)

    W = W.join(S, on=["chrom", "site_pos", "site"], how="left").with_columns(
        pl.when(pl.col("rs_score").is_null()).then(pl.lit("na")).when(pl.col("rs_score") >= 0.8).then(pl.lit("hi")).otherwise(pl.lit("lo")).alias("rs"))
    print(chrom, W.group_by("site", "rs").agg(pl.col("site_pos").n_unique().alias("sites")).sort("site", "rs").rows(), flush=True)
    return W


aggs = []
for c in range(1, 23):
    w = windows(f"chr{c}").select("pos", "site", "offset", "strand", "rs")
    e = pl.read_parquet(f"{R}/mutability_design/work/export_v1ss/chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "ie", "single"]).with_columns(
        pl.col("ref_g").cast(pl.Int8), pl.col("alt_g").cast(pl.Int8))
    x = pl.read_parquet(f"{R}/mutability_design/work/q66/obs_t_chr{c}.parquet", columns=["pos", "alt_g", "phat_c11"])
    assert x.select("pos", "alt_g").equals(e.select("pos", "alt_g")), c
    v = pl.read_parquet(f"{R}/mutability_design/work/v1ss/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_ho"])
    assert v.select("pos", "alt_g").equals(e.select("pos", "alt_g")), c
    e = e.with_columns(x["phat_c11"], v["phat_ho"].alias("phat_v1"))
    b = (pl.read_parquet(f"{R}/imaps_exact/run/baselines/phat_base_chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "phat_caps24", "phat_maps", "phat_imaps"])
         .with_columns(pl.col("ref_g").replace_strict(CODE).cast(pl.Int8), pl.col("alt_g").replace_strict(CODE).cast(pl.Int8)))
    sa = (pl.scan_parquet(SC).filter(pl.col("chrom") == str(c))
          .select("pos", "ref_g", "alt_g", pl.max_horizontal(*[pl.col(f"spliceai_raw_ds_{k}").fill_nan(None) for k in ("ag", "al", "dg", "dl")]).alias("ds"),
                  pl.col("worst_csq_mane").is_in(["missense_variant", "stop_gained", "stop_lost", "start_lost"]).fill_null(False).alias("nonsyn"))
          .collect().with_columns(pl.col("ref_g").replace_strict(CODE).cast(pl.Int8), pl.col("alt_g").replace_strict(CODE).cast(pl.Int8)))
    assert sa.height > 0, c
    xt = (pl.read_parquet(f"{R}/imaps_exact/run/full/ext/chr{c}.parquet", columns=["pos", "ref", "alt", "island", "ag", "lcr", "gapc", "coverage", "nwin", "anc_ok"])
          .select("pos", pl.col("alt").replace_strict(CODE).cast(pl.Int8).alias("alt_f"),
                  (~pl.col("lcr") & ~pl.col("gapc") & pl.col("coverage").is_between(25, 42) & ~pl.col("nwin") & pl.col("anc_ok") & ~pl.col("island") & ~pl.col("ag")).alias("imaps_ok")))
    d = e.join(w, on="pos", how="inner")
    n0 = d.height
    d = d.with_columns(pl.when(pl.col("ref_g") >= 2).then(3 - pl.col("alt_g")).otherwise(pl.col("alt_g")).cast(pl.Int8).alias("alt_f"))
    d = (d.join(b, on=["pos", "ref_g", "alt_g"], how="left").join(sa, on=["pos", "ref_g", "alt_g"], how="left")
         .join(xt, on=["pos", "alt_f"], how="left").with_columns(pl.col("imaps_ok").fill_null(False), pl.col("nonsyn").fill_null(False)))
    assert d.height == n0, c
    d = d.with_columns(pl.when(pl.col("strand") == "-").then(3 - pl.col("ref_g")).otherwise(pl.col("ref_g")).alias("ref_t"),
                       pl.when(pl.col("strand") == "-").then(3 - pl.col("alt_g")).otherwise(pl.col("alt_g")).alias("alt_t"),
                       (pl.col("ie") == 2).alias("pass"),
                       pl.when(pl.col("ds").is_null()).then(-1).when(pl.col("ds") < 0.01).then(0).when(pl.col("ds") < 0.05).then(1)
                       .when(pl.col("ds") < 0.2).then(2).otherwise(3).cast(pl.Int8).alias("sai"))
    p = {m: pl.col(v).cast(pl.Float64).fill_nan(None) for m, v in M.items()}
    aggs.append(d.group_by("site", "offset", "ref_t", "alt_t", "pass", "rs", "sai", "imaps_ok", "nonsyn").agg(
        pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
        *[p[m].is_not_null().sum().alias(f"n_{m}") for m in M],
        *[pl.col("single").filter(p[m].is_not_null()).cast(pl.Int64).sum().alias(f"O_{m}") for m in M],
        *[p[m].sum().alias(f"E_{m}") for m in M], *[(p[m] * (1 - p[m])).sum().alias(f"V_{m}") for m in M]))
    print("chr", c, d.height, "unscored", d.filter(pl.col("sai") == -1).height, flush=True)
k = ["site", "offset", "ref_t", "alt_t", "pass", "rs", "sai", "imaps_ok", "nonsyn"]
t = pl.concat(aggs).group_by(k).sum().sort(k)
t.write_csv("splice_bins_v3.tsv", separator="\t")
print(t.group_by("site", "rs").agg(pl.col("n").sum()).sort("site", "rs"))
print(t.group_by("sai").agg(pl.col("n").sum()).sort("sai"))
print(t.group_by("imaps_ok").agg(pl.col("n").sum()))
print(t.group_by("site", "nonsyn").agg(pl.col("n").sum()).sort("site", "nonsyn"))
