"""Placebo for the polypyrimidine-tract contrast (Lord et al. 2019; Fig. 4d): pyrimidine-to-purine (C>A, C>G, T>A, T>G on the transcript
strand) minus other changes, measured at the tract (acceptor -17 to -5 and -3 of MANE internal introns) and at deep intronic SNVs more than
1,000 bp from any MANE exon, where splicing selection should be absent. Each SNV gets pyr = pyrimidines on the transcript strand in the 13 bp
centred on it (reference genome), so the deep intronic contrast can be reweighted to the tract's pyr x change mix downstream. Introns that
overlap another MANE intron, tract SNVs inside any MANE exon and tract SNVs in introns under 40 bp are dropped; strand = the MANE transcript's. Models, sai and pass as splice_span_v2.py. Writes ppt_placebo.tsv
per grp (ppt, deep), pyr, ref_t, alt_t, pass, sai and model: n, O, E, V."""
import gzip
import re

import numpy as np
import polars as pl

R = "/g/data/jb96/steve/CAPS_extensions_2026"
GTF = f"{R}/mutability_design/data/dl/gencode.v49.annotation.gtf.gz"
SC = f"{R}/benchmark/work/gnomad41_splicing_meta_sai2_sq.parquet"
FA = "/g/data/jb96/References_and_Databases/Homo_sapiens_assembly38.fasta/Homo_sapiens_assembly38.fasta"
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
M = {"SPEX": "phat_v1", "iMAPS-style": "phat_imaps", "CAPS-2024-style": "phat_caps24", "MAPS-style": "phat_maps", "C11": "phat_c11"}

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


def chrom_seq(chrom):
    """Upper-case reference sequence of one chromosome as uint8, read through the .fai offsets."""
    for line in open(FA + ".fai"):
        name, length, offset, nbases, nbytes = line.split("\t")[:5]
        if name == chrom:
            length, offset, nbases, nbytes = int(length), int(offset), int(nbases), int(nbytes)
            with open(FA, "rb") as f:
                f.seek(offset)
                raw = f.read((length // nbases + 1) * nbytes)
            return np.frombuffer(raw.replace(b"\n", b"")[:length].upper(), np.uint8)
    raise KeyError(chrom)


def window_count(mask, pos, h=6):
    """Number of True in mask over 1-based positions pos-h..pos+h."""
    cs = np.concatenate([[0], np.cumsum(mask)])
    return cs[np.clip(pos + h, 0, len(mask))] - cs[np.clip(pos - h - 1, 0, len(mask))]


aggs = []
for c in range(1, 23):
    chrom = f"chr{c}"
    introns, ex_all = [], []
    for (ch, t, s), e in ex.items():
        if ch != chrom:
            continue
        e = sorted(e)
        ex_all += e
        introns += [(e1 + 1, s2 - 1, s) for (a1, e1), (s2, b2) in zip(e[:-1], e[1:])]
    ex_all.sort()
    introns = no_overlap(introns)

    e = pl.read_parquet(f"{R}/mutability_design/work/export_v1ss/chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "ie", "single"]).with_columns(
        pl.col("ref_g").cast(pl.Int8), pl.col("alt_g").cast(pl.Int8))
    x = pl.read_parquet(f"{R}/mutability_design/work/q66/obs_t_chr{c}.parquet", columns=["pos", "alt_g", "phat_c11"])
    assert x.select("pos", "alt_g").equals(e.select("pos", "alt_g")), c
    v = pl.read_parquet(f"{R}/mutability_design/work/v1ss/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_ho"])
    assert v.select("pos", "alt_g").equals(e.select("pos", "alt_g")), c
    e = e.with_columns(x["phat_c11"], v["phat_ho"].alias("phat_v1"))
    del x, v

    pos = e["pos"].to_numpy()
    ii_ = locate(pos, introns)
    st = np.array([a for a, _ in ex_all])
    en = np.maximum.accumulate(np.array([b for _, b in ex_all]))
    j = np.searchsorted(st, pos, side="right") - 1
    left = np.where(j >= 0, pos - en[np.clip(j, 0, None)], 10**9)
    right = np.where(j + 1 < len(st), st[np.clip(j + 1, None, len(st) - 1)] - pos, 10**9)
    dist = np.where(left <= 0, 0, np.minimum(left, right))
    ia = np.clip(ii_, 0, None)
    a_, b_ = np.array([v[0] for v in introns]), np.array([v[1] for v in introns])
    minus = np.array([v[2] == "-" for v in introns])[ia]
    acc = np.where(minus, pos - (a_[ia] - 1), (b_[ia] + 1) - pos)
    ppt = (ii_ >= 0) & (dist > 0) & (b_[ia] - a_[ia] + 1 >= 40) & (((acc >= 5) & (acc <= 17)) | (acc == 3))
    deep = (ii_ >= 0) & (dist > 1000)
    seq = chrom_seq(chrom)
    assert (np.searchsorted(np.array([65, 67, 71, 84]), seq[pos - 1]) == e["ref_g"].to_numpy()).mean() > 0.9999, c
    pyr = np.where(minus, window_count(np.isin(seq, [65, 71]), pos), window_count(np.isin(seq, [67, 84]), pos))
    e = e.with_columns(pl.Series("grp", np.where(ppt, "ppt", np.where(deep, "deep", ""))), pl.Series("minus", minus),
                       pl.Series("pyr", pyr.astype(np.int8))).filter(pl.col("grp") != "")
    del seq, pos, ii_, dist, ppt, deep, pyr, minus, acc

    b = (pl.read_parquet(f"{R}/imaps_exact/run/baselines/phat_base_chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "phat_caps24", "phat_maps", "phat_imaps"])
         .with_columns(pl.col("ref_g").replace_strict(CODE).cast(pl.Int8), pl.col("alt_g").replace_strict(CODE).cast(pl.Int8)))
    sa = (pl.scan_parquet(SC).filter(pl.col("chrom") == str(c))
          .select("pos", "ref_g", "alt_g", pl.max_horizontal(*[pl.col(f"spliceai_raw_ds_{q}").fill_nan(None) for q in ("ag", "al", "dg", "dl")]).alias("ds"))
          .collect().with_columns(pl.col("ref_g").replace_strict(CODE).cast(pl.Int8), pl.col("alt_g").replace_strict(CODE).cast(pl.Int8)))
    assert sa.height > 0, c
    n0 = e.height
    d = e.join(b, on=["pos", "ref_g", "alt_g"], how="left").join(sa, on=["pos", "ref_g", "alt_g"], how="left")
    assert d.height == n0, c
    d = d.with_columns(
        pl.when(pl.col("minus")).then(3 - pl.col("ref_g")).otherwise(pl.col("ref_g")).alias("ref_t"),
        pl.when(pl.col("minus")).then(3 - pl.col("alt_g")).otherwise(pl.col("alt_g")).alias("alt_t"),
        (pl.col("ie") == 2).alias("pass"),
        pl.when(pl.col("ds").is_null()).then(-1).when(pl.col("ds") < 0.01).then(0).when(pl.col("ds") < 0.05).then(1)
        .when(pl.col("ds") < 0.2).then(2).otherwise(3).cast(pl.Int8).alias("sai"))
    p = {m: pl.col(q).cast(pl.Float64).fill_nan(None) for m, q in M.items()}
    aggs.append(d.group_by("grp", "pyr", "ref_t", "alt_t", "pass", "sai").agg(
        pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
        *[p[m].is_not_null().sum().alias(f"n_{m}") for m in M],
        *[pl.col("single").filter(p[m].is_not_null()).cast(pl.Int64).sum().alias(f"O_{m}") for m in M],
        *[p[m].sum().alias(f"E_{m}") for m in M], *[(p[m] * (1 - p[m])).sum().alias(f"V_{m}") for m in M]))
    print(chrom, "introns", len(introns), d.group_by("grp").len().sort("grp").rows(), flush=True)
    del e, d, b, sa
kk = ["grp", "pyr", "ref_t", "alt_t", "pass", "sai"]
t = pl.concat(aggs).group_by(kk).sum().sort(kk)
t.write_csv("ppt_placebo.tsv", separator="\t")
print(t.group_by("grp", "pyr").agg(pl.col("n").sum()).sort("grp", "pyr"))
