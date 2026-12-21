#!/usr/bin/env python3
"""Annotated gnomAD v4.1 genome SNV table for fitting phat per biological stratum.

  build_strata.py BASE.tsv.bgz OUT.parquet [--limit N] [--chroms 21,22]

1. Base table filtered as ../benchmark/build_input.py (filters PASS, AF > 0, AN >= 0.8 x expected AN, 2024
   arithmetic); all consequences kept. Written once to work/base_pass.parquet (reused if present).
2. Per chromosome, adds stratum columns (0-based p0 = pos - 1 for interval lookups):
   region      deep_intronic (intron_variant, > 50 bp from every GENCODE v49 exon), intronic_near (other
               intron_variant), intergenic (worst_csq_all NA or non-gene-body, > 5 kb from every v49 gene, as
               phat_intergenic.tsv), near_gene (other non-gene-body), synonymous, missense, other_genic
   phastcons   inside a UCSC phastConsElements100way element (hg38)
   cpg_island  inside a UCSC cpgIslandExt island (hg38)
   recomb      deCODE 2019 sex-averaged rate (UCSC recombAvg.bw, hg38), NULL where no interval
   rt, rt_slope  mean UW Repli-seq wave signal over 11 cell lines (hg19, 1 kb grid; higher = earlier), and
               (rt at +50 kb - rt at -50 kb) / 100 kb, both lifted to hg38 by the nearest lifted grid point
               within 1 kb; rt_slope sign flipped where the chain maps to the - strand
   rep_strand  leading_tmpl / lagging_tmpl: strand of the folded base (ref C/A) relative to fork direction
               (fork moves towards later replication; with forks moving right the + strand is the lagging-
               strand template); NULL where |rt_slope| is below its genome median
   gc1k, gc10k G+C fraction of non-N bases in the fixed 1 kb / 10 kb bin holding the variant (hg38 FASTA)
   ctx5        5-mer around the variant on the folded strand (middle base = ref)
   gene_id, tx_strand, tss_dist, testis_tpm  for variants in exactly one gene (n_genes_all = 1): tx_strand
               coding if the folded base is on the gene's coding (non-template) strand else template (as
               strand_split.py); tss_dist = distance downstream of the v49 gene start along the gene; testis
               median TPM from GTEx v8
   block       1 Mb block id for the bootstrap
"""
import argparse
import gzip
import os
import sys
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bwlite  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = f"{HERE}/ext"
GTF = "/g/data/jb96/steve/spliceai_patch/reference_files2/gencode.v49.annotation.gtf.gz"
FASTA = "/g/data/jb96/References_and_Databases/Homo_sapiens_assembly38.fasta/Homo_sapiens_assembly38.fasta"
GTEX = "/g/data/jb96/References_and_Databases/gtex/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
CHROMS = [str(c) for c in range(1, 23)] + ["X", "Y"]
XX, XY = 38942, 37273
AN_MIN = {2 * (XX + XY): 0.8 * 2 * (XX + XY), XY + 2 * XX: 0.8 * (XY + XX * 2), XY: 0.8 * XY}
NON_GENE_BODY = ("intergenic_variant", "upstream_gene_variant", "downstream_gene_variant",
                 "regulatory_region_variant", "TF_binding_site_variant")
SCHEMA = pa.schema([
    ("chrom", pa.string()), ("pos", pa.int32()), ("context", pa.string()), ("ref", pa.string()),
    ("alt", pa.string()), ("methylation_level", pa.float64()), ("AC", pa.float64()), ("AN", pa.float64()),
    ("an_expected", pa.float64()), ("coverage", pa.float64()), ("csq", pa.string()), ("region", pa.string()),
    ("phastcons", pa.bool_()), ("cpg_island", pa.bool_()), ("recomb", pa.float64()), ("rt", pa.float64()),
    ("rt_slope", pa.float64()), ("rep_strand", pa.string()), ("gc1k", pa.float64()), ("gc10k", pa.float64()),
    ("ctx5", pa.string()), ("gene_id", pa.string()), ("tx_strand", pa.string()), ("tss_dist", pa.float64()),
    ("testis_tpm", pa.float64()), ("block", pa.int32())])
COMP = bytes.maketrans(b"ACGTN", b"TGCAN")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def merged(iv):
    """Sorted (start, end) inclusive intervals -> merged arrays."""
    iv.sort()
    s, e = [], []
    for a, b in iv:
        if s and a <= e[-1] + 1:
            e[-1] = max(e[-1], b)
        else:
            s.append(a)
            e.append(b)
    return np.array(s, dtype=np.int64), np.array(e, dtype=np.int64)


def inside(s, e, x):
    i = np.searchsorted(s, x, side="right") - 1
    return (i >= 0) & (x <= e[np.maximum(i, 0)])


def read_gtf():
    exons = {c: [] for c in CHROMS}
    genes = []
    with gzip.open(GTF, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            x = line.split("\t", 9)
            ch = x[0].removeprefix("chr")
            if ch not in exons:
                continue
            if x[2] == "exon":
                exons[ch].append((int(x[3]) - 50, int(x[4]) + 50))
            elif x[2] == "gene":
                gid = x[8].split('gene_id "', 1)[1].split('"', 1)[0].split(".", 1)[0]
                genes.append((gid, ch, int(x[3]), int(x[4]), x[6]))
    g = pd.DataFrame(genes, columns=["gene_id", "chrom", "start", "end", "strand"]).drop_duplicates("gene_id")
    ex = {c: merged(v) for c, v in exons.items()}
    gw = {c: merged([(a - 5000, b + 5000) for a, b in zip(d.start, d.end)]) for c, d in g.groupby("chrom")}
    return ex, gw, g


def read_ucsc_intervals(path, col_chrom=1):
    d = pd.read_csv(path, sep="\t", header=None, usecols=[col_chrom, col_chrom + 1, col_chrom + 2],
                    names=["chrom", "start", "end"])
    d["chrom"] = d.chrom.str.removeprefix("chr")
    # BED 0-based half-open -> 1-based inclusive
    return {c: merged(list(zip(x.start + 1, x.end))) for c, x in d.groupby("chrom")}


def rt_track():
    """Mean Repli-seq wave signal (hg19 1 kb grid) and slope, lifted to hg38 grid points."""
    fs = sorted(f for f in os.listdir(f"{EXT}/repliseq") if f.endswith(".bigWig"))
    m = None
    for f in fs:
        d = bwlite.read_bigwig(f"{EXT}/repliseq/{f}")[["chrom", "start", "value"]]
        d = d.rename(columns={"value": f})
        m = d if m is None else m.merge(d, on=["chrom", "start"], how="outer")
    m["rt"] = m[fs].mean(axis=1, skipna=True)
    m["n_lines"] = m[fs].notna().sum(axis=1)
    m = m[m.n_lines >= 6][["chrom", "start", "rt"]].sort_values(["chrom", "start"])
    chain = bwlite.Chain(f"{EXT}/liftover/hg19ToHg38.over.chain.gz")
    out = []
    for c, d in m.groupby("chrom"):
        s = d.start.to_numpy()
        r = d.rt.to_numpy()
        lo = np.searchsorted(s, s - 50000)
        hi = np.searchsorted(s, s + 50000, side="right") - 1
        ok = (s[lo] <= s - 49000) & (s[hi] >= s + 49000)
        slope = np.where(ok, (r[hi] - r[lo]) / ((s[hi] - s[lo]) / 1e5), np.nan)
        mid = s + 500
        qc, qp, qs = chain.lift(c, mid)
        k = qc == c  # same chromosome only
        out.append(pd.DataFrame({"chrom": c.removeprefix("chr"), "p0": qp[k], "rt": r[k],
                                 "rt_slope": np.where(qs[k] == "-", -slope[k], slope[k])}))
    t = pd.concat(out).sort_values(["chrom", "p0"]).drop_duplicates(["chrom", "p0"])
    return {c: (d.p0.to_numpy(), d.rt.to_numpy(), d.rt_slope.to_numpy()) for c, d in t.groupby("chrom")}


def nearest(pts, x, maxd):
    """Index into sorted pts of the nearest point to each x, -1 if further than maxd."""
    i = np.clip(np.searchsorted(pts, x), 1, len(pts) - 1)
    j = np.where(np.abs(pts[i - 1] - x) <= np.abs(pts[i] - x), i - 1, i)
    return np.where(np.abs(pts[j] - x) <= maxd, j, -1)


def fasta_chrom(ch, fai):
    name, length, off, lb, lbytes = fai[f"chr{ch}"]
    with open(FASTA, "rb") as f:
        f.seek(off)
        nlines = (length + lb - 1) // lb
        raw = f.read(nlines * lbytes)
    return np.frombuffer(raw.replace(b"\n", b"").replace(b"\r", b"")[:length].upper(), dtype=np.uint8)


def gc_bins(seq, size):
    n = len(seq) // size + 1
    pad = np.zeros(n * size, dtype=np.uint8)
    pad[:len(seq)] = seq
    b = pad.reshape(n, size)
    gc = ((b == ord("G")) | (b == ord("C"))).sum(1)
    at = ((b == ord("A")) | (b == ord("T"))).sum(1)
    return np.where(gc + at > 0.5 * size, gc / np.maximum(gc + at, 1), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chroms", default=",".join(CHROMS))
    a = ap.parse_args()
    chroms = a.chroms.split(",")
    con = duckdb.connect()
    con.execute(f"SET threads={int(os.environ.get('PBS_NCPUS', '4'))}")
    if os.environ.get("CAPS_MEM_GB"):
        con.execute(f"SET memory_limit='{os.environ['CAPS_MEM_GB']}GB'")
    if os.environ.get("PBS_JOBFS"):
        con.execute(f"SET temp_directory='{os.environ['PBS_JOBFS']}/duckdb_tmp'")
    con.execute("SET preserve_insertion_order=false")

    passp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "base_pass.parquet" if not a.limit
                         else f"base_pass_limit{a.limit}.parquet")
    if not os.path.exists(passp):
        types = {"methylation_level": "INTEGER", "coverage": "DOUBLE", "AC": "BIGINT", "AN": "BIGINT",
                 "AF": "DOUBLE", "an_expected": "BIGINT", "n_genes_all": "INTEGER", "n_canon_genes": "INTEGER"}
        with gzip.open(a.base, "rt") as f:
            cols = f.readline().rstrip("\n").split("\t")
        spec = ", ".join(f"'{c}': '{types.get(c, 'VARCHAR')}'" for c in cols)
        an_case = " ".join(f"WHEN {k} THEN {v!r}" for k, v in AN_MIN.items())
        lim = f"LIMIT {a.limit}" if a.limit else ""
        con.execute(f"""COPY (SELECT replace(split_part(locus, ':', 1), 'chr', '') AS chrom,
              CAST(split_part(locus, ':', 2) AS INTEGER) AS pos,
              json_extract_string(alleles, '$[0]') AS ref_g, json_extract_string(alleles, '$[1]') AS alt_g,
              context, ref, alt, methylation_level, coverage, AC, AN, an_expected, worst_csq_all,
              gene_ids_all, n_genes_all
            FROM (SELECT * FROM read_csv('{a.base}', delim='\t', header=true, nullstr='NA',
                  compression='gzip', columns={{{spec}}}) {lim})
            WHERE filters = 'PASS' AND AF > 0 AND AN >= (CASE an_expected {an_case} END))
            TO '{passp}.tmp' (FORMAT parquet, COMPRESSION zstd)""")
        os.replace(f"{passp}.tmp", passp)
        log(f"wrote {passp}")
    log(f"{passp}: {con.execute(f'SELECT count(*) FROM read_parquet({passp!r})').fetchone()[0]:,} rows")

    ex, gw, genes = read_gtf()
    log(f"GENCODE v49: {len(genes):,} genes")
    gtex = pd.read_csv(GTEX, sep="\t", skiprows=2, usecols=["Name", "Testis"])
    gtex["gene_id"] = gtex.Name.str.split(".").str[0]
    genes = genes.merge(gtex.groupby("gene_id").Testis.max().rename("testis_tpm").reset_index(),
                        on="gene_id", how="left").set_index("gene_id")
    phc = read_ucsc_intervals(f"{EXT}/phastcons/phastConsElements100way.txt.gz")
    cpi = read_ucsc_intervals(f"{EXT}/cpg_island/cpgIslandExt.txt.gz")
    rec = bwlite.read_bigwig(f"{EXT}/recomb/recombAvg.bw")
    rec["chrom"] = rec.chrom.str.removeprefix("chr")
    rec = {c: (d.start.to_numpy(), d.end.to_numpy(), d.value.to_numpy())
           for c, d in rec.sort_values(["chrom", "start"]).groupby("chrom")}
    rt = rt_track()
    rt_med = np.nanmedian(np.abs(np.concatenate([v[2] for v in rt.values()])))
    log(f"tracks loaded; |rt_slope| genome median {rt_med:.3f} per 100 kb")
    fai = {}
    with open(f"{FASTA}.fai") as f:
        for line in f:
            x = line.split("\t")
            fai[x[0]] = (x[0], int(x[1]), int(x[2]), int(x[3]), int(x[4]))

    writer = None
    for ch in chroms:
        v = con.execute(f"""SELECT chrom, pos, ref_g, context, ref, alt, methylation_level, coverage, AC, AN,
              an_expected, worst_csq_all, gene_ids_all, n_genes_all FROM read_parquet('{passp}')
            WHERE chrom = '{ch}' ORDER BY pos""").df()
        if v.empty:
            continue
        pos = v.pos.to_numpy().astype(np.int64)
        p0 = pos - 1
        csq = v.worst_csq_all.fillna("NA").to_numpy()
        intron = csq == "intron_variant"
        ngb = (csq == "NA") | np.isin(csq, NON_GENE_BODY)
        near_ex = inside(*ex[ch], pos) if len(ex[ch][0]) else np.zeros(len(v), bool)
        near_g = inside(*gw[ch], pos) if ch in gw else np.zeros(len(v), bool)
        region = np.select(
            [intron & ~near_ex, intron, ngb & ~near_g, ngb, csq == "synonymous_variant", csq == "missense_variant"],
            ["deep_intronic", "intronic_near", "intergenic", "near_gene", "synonymous", "missense"], "other_genic")
        out = pd.DataFrame({"chrom": ch, "pos": pos.astype(np.int32), "context": v.context, "ref": v.ref,
                            "alt": v.alt, "methylation_level": v.methylation_level, "AC": v.AC, "AN": v.AN,
                            "an_expected": v.an_expected, "coverage": v.coverage, "csq": v.worst_csq_all,
                            "region": region})
        out["phastcons"] = inside(*phc[ch], pos) if ch in phc else False
        out["cpg_island"] = inside(*cpi[ch], pos) if ch in cpi else False
        if ch in rec:
            s, e, r = rec[ch]
            i = np.searchsorted(s, p0, side="right") - 1
            ok = (i >= 0) & (p0 < e[np.maximum(i, 0)])
            out["recomb"] = np.where(ok, r[np.maximum(i, 0)], np.nan)
        else:
            out["recomb"] = np.nan
        plus = (v.ref_g == v.ref).to_numpy()  # folded base on the + strand
        if ch in rt:
            pts, r, sl = rt[ch]
            j = nearest(pts, p0, 500)
            out["rt"] = np.where(j >= 0, r[j], np.nan)
            slope = np.where(j >= 0, sl[j], np.nan)
            out["rt_slope"] = slope
            # slope < 0: rt falls to the right, forks move right, + strand is the lagging-strand template.
            lag = np.where(slope < 0, plus, ~plus)
            out["rep_strand"] = np.where(np.isnan(slope) | (np.abs(slope) < rt_med), None,
                                         np.where(lag, "lagging_tmpl", "leading_tmpl"))
        else:
            out["rt"], out["rt_slope"], out["rep_strand"] = np.nan, np.nan, None
        seq = fasta_chrom(ch, fai)
        g1, g10 = gc_bins(seq, 1000), gc_bins(seq, 10000)
        out["gc1k"] = g1[p0 // 1000]
        out["gc10k"] = g10[p0 // 10000]
        idx = np.clip(p0[:, None] + np.arange(-2, 3)[None, :], 0, len(seq) - 1)
        k5 = seq[idx]
        k5 = np.where(plus[:, None], k5, np.frombuffer(bytes(range(256)).translate(COMP), np.uint8)[k5][:, ::-1])
        ctx3 = np.frombuffer(v.context.str.cat().encode(), np.uint8).reshape(-1, 3)
        bad = (k5[:, 1:4] != ctx3).any(1)
        ctx5 = k5.copy().view("S5").ravel().astype(str)
        if bad.mean() > 0.001:
            raise SystemExit(f"chr{ch}: 5-mer middle != context for {bad.sum():,} of {len(v):,} rows")
        out["ctx5"] = np.where(bad, None, ctx5)
        one = ((v.n_genes_all == 1) & v.gene_ids_all.notna()).fillna(False).to_numpy(dtype=bool)
        gid = np.full(len(v), None, dtype=object)
        gid[one] = v.gene_ids_all[one].str.split("|").str[0].str.split(".").str[0].to_numpy()
        gi = genes.reindex(pd.Index(gid))
        gstr = gi.strand.to_numpy()
        has = pd.notna(gstr) & np.isin(gstr, ["+", "-"])
        out["gene_id"] = np.where(has, gid, None)
        out["tx_strand"] = np.where(has, np.where(plus == (gstr == "+"), "coding", "template"), None)
        out["tss_dist"] = np.where(has, np.where(gstr == "+", pos - gi.start.to_numpy(),
                                                 gi.end.to_numpy() - pos), np.nan)
        out["testis_tpm"] = np.where(has, gi.testis_tpm.to_numpy(), np.nan)
        out["block"] = (CHROMS.index(ch) * 1000 + pos // 1_000_000).astype(np.int32)
        t = pa.Table.from_pandas(out, schema=SCHEMA, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(f"{a.out}.tmp", SCHEMA, compression="zstd")
        writer.write_table(t)
        log(f"chr{ch}: {len(out):,} rows; deep_intronic {np.sum(region == 'deep_intronic'):,}, "
            f"intergenic {np.sum(region == 'intergenic'):,}, phastcons {out.phastcons.mean():.3f}, "
            f"rt NA {out.rt.isna().mean():.3f}, recomb NA {out.recomb.isna().mean():.3f}, "
            f"ctx5 mismatches {bad.sum():,}, one-gene {has.sum():,}")
        del v, out, t, seq
    if writer is None:
        raise SystemExit("no rows written")
    writer.close()
    os.replace(f"{a.out}.tmp", a.out)
    log(f"done -> {a.out}")


if __name__ == "__main__":
    main()
