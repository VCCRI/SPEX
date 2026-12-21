"""Linked-selection check: splice_span_v2.py with each exon and intron also labelled by its MANE transcript's gnomAD v4.1
LOEUF decile (dec, lof.oe_ci.upper_bin_decile + 1, 1 = most constrained, 0 = none). Grouped by
kind, bin, dec, pass, sai, chrom and mhc (chr6:28.5-33.5 Mb). Writes splice_span_loeuf_chr.tsv.
Otherwise as splice_span_v2.py: synonymous SNVs in MANE Select exons (more than 10 bases from an exon end) and MANE Select intronic SNVs
by distance to the nearest MANE exon (1-20, 21-50, 51-200, 201-500, 501-1000, 1001-5000, > 5000), under the same models and splits as
splice_bins_v3.py. Exons and introns overlapping another MANE transcript's exon or intron are dropped; intronic SNVs inside any MANE exon
are dropped. hi = all splice sites flanking the exon or intron have reference score >= 0.8. Strand = the MANE transcript's; ref_t/alt_t on that
strand (A0 C1 G2 T3). sai = max raw SpliceAI delta class (-1 unscored, 0 < 0.01, 1 < 0.05, 2 < 0.2, 3 >= 0.2); imaps_ok = iMAPS's own
exclusions; pass = ie == 2. Output per kind, bin, hi, ref_t, alt_t, pass, sai, imaps_ok and model: n, O, E, V."""
import gzip
import re

import numpy as np
import polars as pl

R = "/g/data/jb96/steve/CAPS_extensions_2026"
GTF = f"{R}/mutability_design/data/dl/gencode.v49.annotation.gtf.gz"
SITES = "/g/data/jb96/steve/spliceai_patch/rse/annotated_sites_only/genome_wide_annotated_sites_scores.txt"
CONSTRAINT = f"{R}/residual/data/gnomad.v4.1.constraint_metrics.tsv"
SC = f"{R}/benchmark/work/gnomad41_splicing_meta_sai2_sq.parquet"
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
M = {"SPEX": "phat_v1", "iMAPS-style": "phat_imaps", "CAPS-2024-style": "phat_caps24", "MAPS-style": "phat_maps", "C11": "phat_c11"}

con = pl.read_csv(CONSTRAINT, separator="\t", null_values="NA", infer_schema_length=0).filter(
    pl.col("transcript").str.starts_with("ENST") & pl.col("lof.oe_ci.upper_bin_decile").is_not_null()).unique("transcript", keep="none")
dec_of = dict(zip(con["transcript"], con["lof.oe_ci.upper_bin_decile"].cast(pl.Int8) + 1))
assert len(dec_of) > 15000, len(dec_of)

ex = {}
with gzip.open(GTF, "rt") as fh:
    for line in fh:
        if "MANE_Select" not in line:
            continue
        f = line.split("\t")
        if f[2] != "exon" or not re.fullmatch(r"chr\d+", f[0]):
            continue
        t = re.search(r"transcript_id \"([^\".]+)", f[8]).group(1)
        ex.setdefault((f[0], t, f[6]), []).append((int(f[3]), int(f[4])))

S = (pl.read_csv(SITES, separator="\t", schema_overrides={"CHROM": pl.Utf8}).filter(pl.col("SOURCE") == "mane")
     .group_by("CHROM", "POS", "SITE_TYPE").agg(pl.col("SCORE").max()))
hit = sum(t in dec_of for _, t, _ in ex)
print("MANE transcripts", len(ex), "with LOEUF decile", hit, flush=True)
assert hit > 0.85 * len(ex), hit
hi_site = {(f"chr{c}", p, s) for c, p, s, v in S.iter_rows() if v >= 0.8}


def no_overlap(iv):
    """Keep intervals (start, end, ...) that overlap no other interval in the list."""
    iv = sorted(iv)
    keep = [True] * len(iv)
    mx, mi = -1, -1
    for i, (a, b, *_) in enumerate(iv):
        if a <= mx:
            keep[i] = keep[mi] = False
        if b > mx:
            mx, mi = b, i
    return [v for v, k in zip(iv, keep) if k]


def locate(pos, iv):
    """Index into iv (sorted, non-overlapping) of the interval holding each position, -1 if none."""
    st = np.array([v[0] for v in iv]) if iv else np.array([0])
    en = np.array([v[1] for v in iv]) if iv else np.array([-1])
    i = np.searchsorted(st, pos, side="right") - 1
    ok = (i >= 0) & (pos <= en[np.clip(i, 0, None)])
    return np.where(ok, i, -1)


aggs = []
for c in range(1, 23):
    chrom = f"chr{c}"
    exons, introns = [], []
    for (ch, t, s), e in ex.items():
        if ch != chrom:
            continue
        e = sorted(e)
        # site positions: plus strand donor = exon end, acceptor = next exon start; minus strand reversed
        for k, (a, b) in enumerate(e):
            flank = []
            if k > 0:
                flank.append((a, "acceptor" if s == "+" else "donor"))
            if k < len(e) - 1:
                flank.append((b, "donor" if s == "+" else "acceptor"))
            exons.append((a, b, s, all((chrom, p, st) in hi_site for p, st in flank), dec_of.get(t, 0)))
        for (a1, e1), (s2, b2) in zip(e[:-1], e[1:]):
            h = (chrom, e1, "donor" if s == "+" else "acceptor") in hi_site and (chrom, s2, "acceptor" if s == "+" else "donor") in hi_site
            introns.append((e1 + 1, s2 - 1, s, h, dec_of.get(t, 0)))
    ex_all = sorted((a, b) for a, b, *_ in exons)
    exons, introns = no_overlap(exons), no_overlap(introns)
    print(chrom, "exons", len(exons), "introns", len(introns), flush=True)

    e = pl.read_parquet(f"{R}/mutability_design/work/export_v1ss/chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "ie", "single"]).with_columns(
        pl.col("ref_g").cast(pl.Int8), pl.col("alt_g").cast(pl.Int8))
    x = pl.read_parquet(f"{R}/mutability_design/work/q66/obs_t_chr{c}.parquet", columns=["pos", "alt_g", "phat_c11"])
    assert x.select("pos", "alt_g").equals(e.select("pos", "alt_g")), c
    v = pl.read_parquet(f"{R}/mutability_design/work/v1ss/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_ho"])
    assert v.select("pos", "alt_g").equals(e.select("pos", "alt_g")), c
    e = e.with_columns(x["phat_c11"], v["phat_ho"].alias("phat_v1"))
    del x, v

    pos = e["pos"].to_numpy()
    ie_, ii_ = locate(pos, exons), locate(pos, introns)
    # distance to the nearest MANE exon (any transcript, overlaps included): 0 inside one
    st = np.array([a for a, _ in ex_all])
    en = np.maximum.accumulate(np.array([b for _, b in ex_all]))
    j = np.searchsorted(st, pos, side="right") - 1
    left = np.where(j >= 0, pos - en[np.clip(j, 0, None)], 10**9)
    right = np.where(j + 1 < len(st), st[np.clip(j + 1, None, len(st) - 1)] - pos, 10**9)
    dist = np.where(left <= 0, 0, np.minimum(left, right))
    ea, eb = np.array([v[0] for v in exons]), np.array([v[1] for v in exons])
    k = np.clip(ie_, 0, None)
    inner = np.minimum(pos - ea[k], eb[k] - pos) + 1
    es, eh = np.array([v[2] == "-" for v in exons]), np.array([v[3] for v in exons])
    ia = np.clip(ii_, 0, None)
    is_, ih = np.array([v[2] == "-" for v in introns]), np.array([v[3] for v in introns])
    ed, idc = np.array([v[4] for v in exons]), np.array([v[4] for v in introns])
    e = e.with_columns(pl.Series("ie_", ie_), pl.Series("ii_", ii_), pl.Series("dist", dist), pl.Series("inner", inner),
                       pl.Series("minus", np.where(ie_ >= 0, es[k], is_[ia])), pl.Series("hi", np.where(ie_ >= 0, eh[k], ih[ia])),
                       pl.Series("dec", np.where(ie_ >= 0, ed[k], idc[ia]).astype(np.int8)))
    e = e.filter(((pl.col("ie_") >= 0) & (pl.col("ii_") < 0) & (pl.col("inner") > 10)) | ((pl.col("ii_") >= 0) & (pl.col("dist") > 0)))

    b = (pl.read_parquet(f"{R}/imaps_exact/run/baselines/phat_base_chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "phat_caps24", "phat_maps", "phat_imaps"])
         .with_columns(pl.col("ref_g").replace_strict(CODE).cast(pl.Int8), pl.col("alt_g").replace_strict(CODE).cast(pl.Int8)))
    sa = (pl.scan_parquet(SC).filter(pl.col("chrom") == str(c))
          .select("pos", "ref_g", "alt_g", pl.max_horizontal(*[pl.col(f"spliceai_raw_ds_{q}").fill_nan(None) for q in ("ag", "al", "dg", "dl")]).alias("ds"),
                  (pl.col("worst_csq_mane") == "synonymous_variant").fill_null(False).alias("syn"))
          .collect().with_columns(pl.col("ref_g").replace_strict(CODE).cast(pl.Int8), pl.col("alt_g").replace_strict(CODE).cast(pl.Int8)))
    assert sa.height > 0, c
    xt = (pl.read_parquet(f"{R}/imaps_exact/run/full/ext/chr{c}.parquet", columns=["pos", "ref", "alt", "island", "ag", "lcr", "gapc", "coverage", "nwin", "anc_ok"])
          .select("pos", pl.col("alt").replace_strict(CODE).cast(pl.Int8).alias("alt_f"),
                  (~pl.col("lcr") & ~pl.col("gapc") & pl.col("coverage").is_between(25, 42) & ~pl.col("nwin") & pl.col("anc_ok") & ~pl.col("island") & ~pl.col("ag")).alias("imaps_ok")))
    n0 = e.height
    d = e.with_columns(pl.when(pl.col("ref_g") >= 2).then(3 - pl.col("alt_g")).otherwise(pl.col("alt_g")).cast(pl.Int8).alias("alt_f"))
    d = (d.join(b, on=["pos", "ref_g", "alt_g"], how="left").join(sa, on=["pos", "ref_g", "alt_g"], how="left")
         .join(xt, on=["pos", "alt_f"], how="left").with_columns(pl.col("imaps_ok").fill_null(False), pl.col("syn").fill_null(False)))
    assert d.height == n0, c
    d = d.with_columns(
        pl.when(pl.col("ie_") >= 0).then(pl.lit("synonymous")).otherwise(pl.lit("intron")).alias("kind"),
        pl.when(pl.col("ie_") >= 0).then(pl.lit("exon")).when(pl.col("dist") <= 20).then(pl.lit("1-20")).when(pl.col("dist") <= 50).then(pl.lit("21-50"))
        .when(pl.col("dist") <= 200).then(pl.lit("51-200")).when(pl.col("dist") <= 500).then(pl.lit("201-500"))
        .when(pl.col("dist") <= 1000).then(pl.lit("501-1000")).when(pl.col("dist") <= 5000).then(pl.lit("1001-5000")).otherwise(pl.lit(">5000")).alias("bin"),
        pl.when(pl.col("minus")).then(3 - pl.col("ref_g")).otherwise(pl.col("ref_g")).alias("ref_t"),
        pl.when(pl.col("minus")).then(3 - pl.col("alt_g")).otherwise(pl.col("alt_g")).alias("alt_t"),
        (pl.col("ie") == 2).alias("pass"),
        pl.when(pl.col("ds").is_null()).then(-1).when(pl.col("ds") < 0.01).then(0).when(pl.col("ds") < 0.05).then(1)
        .when(pl.col("ds") < 0.2).then(2).otherwise(3).cast(pl.Int8).alias("sai"))
    d = d.filter((pl.col("kind") == "intron") | pl.col("syn"))
    p = {m: pl.col(q).cast(pl.Float64).fill_nan(None) for m, q in M.items()}
    d = d.with_columns(pl.lit(c).alias("chrom"), (pl.lit(c == 6) & pl.col("pos").is_between(28_500_000, 33_500_000)).alias("mhc"))
    aggs.append(d.group_by("kind", "bin", "dec", "pass", "sai", "chrom", "mhc").agg(
        pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
        *[p[m].is_not_null().sum().alias(f"n_{m}") for m in M],
        *[pl.col("single").filter(p[m].is_not_null()).cast(pl.Int64).sum().alias(f"O_{m}") for m in M],
        *[p[m].sum().alias(f"E_{m}") for m in M], *[(p[m] * (1 - p[m])).sum().alias(f"V_{m}") for m in M]))
    print(chrom, d.group_by("kind", "bin").len().sort("kind", "bin").rows(), flush=True)
    del e, d, b, sa, xt
kk = ["kind", "bin", "dec", "pass", "sai", "chrom", "mhc"]
t = pl.concat(aggs).group_by(kk).sum().sort(kk)
t.write_csv("splice_span_loeuf_chr.tsv", separator="\t")
print(t.group_by("kind", "dec").agg(pl.col("n").sum()).sort("kind", "dec"))
