#!/usr/bin/env python3
"""Possible-site build.

For one autosome: every callable reference base x 3 alternative alleles, folded to a pyrimidine centre, with its outcome in
gnomAD v4.1 genomes and its annotation. Written in 10-Mb chunks as row groups of one parquet file per chromosome.

Callable position: reference base and the 3 bases each side are ACGT, and >= 80% of gnomAD v3.0.1 genome samples have depth > 10
(coverage file, data/cov). A possible SNV is excluded (not written; counted) if its gnomAD record has AC > 0 and fails filters. A whole position (all
3 alleles) is excluded if any gnomAD record at it has AN < 0.8 x the chromosome's maximum AN, so low-AN positions are dropped
for observed and unobserved alleles alike (positions with no record at all rely on the coverage criterion).
Records whose reference base disagrees with GRCh38 are dropped (counted); de novo SNVs whose ref disagrees are dropped (counted).
Outcome: 0 = not observed (no record, or an AC0 record), 1 = singleton (AC == 1, PASS), 2 = AC >= 2 (PASS).

Columns
  pos int32 (1-based GRCh38), ctx int16 (folded 7-mer x alt id, 0..24575: ((flank6 * 2 + centre) * 3 + alt)), flank6 = sum over
  the six flanking bases (folded strand, order -3,-2,-1,+1,+2,+3) of code * 4^i with A0 C1 G2 T3; centre C0 T1; alt index among
  the other three bases in ACGT order), meth int8 (CpG: gnomAD methylation BED score 0-15; 17 = CpG with no score; 16 = not CpG),
  outcome int8, dnm int8 (de novo SNVs at this site and allele, genome studies), csq int8 (outcome 1 or 2 only: 1 synonymous,
  2 missense, 3 other coding/splice/LoF, 0 other; -1 for outcome 0), cov_med uint8, cov10 uint8 (percent > 10x),
  flags uint16 (bits below), te int8 (0 none, 1 Alu, 2 L1, 3 other TE; +4 if milliDiv < 50 (young)), umap int8 (k100 Umap:
  0 < 0.5, 1 0.5-<1, 2 = 1), tss int8 (distance to nearest GENCODE TSS: 0 <1 kb, 1 1-5 kb, 2 5-20 kb, 3 20-100 kb, 4 >= 100 kb)
Flags: 0 N1 (intergenic >= 20 kb from any gene, or intronic >= 500 bp from any exon; outside phastCons100 and cCREs),
  1 N1s (same at 50 kb / 2 kb), 2 CpG island, 3 phastCons100 element, 4 cCRE, 5 segdup, 6 LCR (Li 2014), 7 simple repeat or
  low complexity (rmsk), 8 G4 motif (either strand), 9 Z-DNA-like alternating purine/pyrimidine run >= 12 bp, 10 another PASS
  gnomAD SNV with AC > 0 within 2 bp, 11 in a gene, 12 in an exon
Also writes <out>/chr{N}.gc1mb.parquet (GC fraction of ACGT bases per 1-Mb block) and chr{N}.json (counts).
"""
import argparse
import gzip
import json
import os
import re
import sys
import time

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pyBigWig

D = os.path.dirname(os.path.abspath(__file__))
DL = os.path.join(D, "data", "dl")
FASTA = "/g/data/jb96/References_and_Databases/Homo_sapiens_assembly38.fasta/Homo_sapiens_assembly38.fasta"
BASE = ("/g/data/jb96/steve/CAPS_extensions_2026/data/gnomad_pipeline/base_table/"
        "gnomad_v4.1_genomes_base_table_all_20261011_methfix.parquet")
METH = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/data/methylation.bed"
LCR = "/g/data/jb96/References_and_Databases/low_complexity_regions/btu356_LCR-hs38.bed"
UMAP = "/g/data/jb96/References_and_Databases/umap_hg38_k100/k100.Umap.MultiTrackMappability.bw"
CHUNK = 10_000_000
CODE = np.full(256, 4, np.int8)
for i, b in enumerate(b"ACGT"):
    CODE[b] = i
    CODE[b + 32] = i  # lower case
COMP = np.array([3, 2, 1, 0, 4], np.int8)



def read_noheader(path, **kw):
    """polars 2.x names headerless columns column_0, column_1, ...; rename to 1-based column_1, column_2, ... (as used here)."""
    df = pl.read_csv(path, has_header=False, **kw)
    return df.rename({c: f"column_{i + 1}" for i, c in enumerate(df.columns)})

def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def read_chrom(c):
    idx = {l.split("\t")[0]: l.split("\t") for l in open(FASTA + ".fai")}
    _, L, off, lb, lw = idx[c][:5]
    L, off, lb, lw = int(L), int(off), int(lb), int(lw)
    with open(FASTA, "rb") as fh:
        fh.seek(off)
        raw = fh.read(L + L // lb + 1)
    s = np.frombuffer(raw, np.uint8)
    s = s[(s != 10) & (s != 13)][:L]
    assert len(s) == L, (c, len(s), L)
    return CODE[s]


def mask(starts, ends, L):
    """0-based half-open intervals -> bool mask"""
    d = np.zeros(L + 1, np.int32)
    s = np.clip(np.asarray(starts, np.int64), 0, L)
    e = np.clip(np.asarray(ends, np.int64), 0, L)
    ok = e > s
    np.add.at(d, s[ok], 1)
    np.add.at(d, e[ok], -1)
    return np.cumsum(d[:-1]) > 0


def ucsc(path, c, cols):
    df = read_noheader(path, separator="\t", infer_schema_length=0, quote_char=None)
    return df.filter(pl.col(f"column_{cols[0]}") == c)


def annotations(c, L, seq):
    log("annotations")
    a = {}
    gtf = read_noheader(os.path.join(DL, "gencode.v49.annotation.gtf.gz"), separator="\t", comment_prefix="#",
                      infer_schema_length=0, quote_char=None).filter(pl.col("column_1") == c)
    gtf = gtf.with_columns(pl.col("column_4").cast(pl.Int64), pl.col("column_5").cast(pl.Int64))
    genes = gtf.filter(pl.col("column_3") == "gene")
    exons = gtf.filter(pl.col("column_3") == "exon")
    tx = gtf.filter(pl.col("column_3") == "transcript")
    gs, ge = genes["column_4"].to_numpy() - 1, genes["column_5"].to_numpy()
    es, ee = exons["column_4"].to_numpy() - 1, exons["column_5"].to_numpy()
    a["gene"] = mask(gs, ge, L)
    a["exon"] = mask(es, ee, L)
    tss = np.where(tx["column_7"].to_numpy() == "+", tx["column_4"].to_numpy() - 1, tx["column_5"].to_numpy() - 1)
    a["tss_sorted"] = np.unique(tss)
    pc = ucsc(os.path.join(DL, "phastConsElements100way.txt.gz"), c, (2,))
    a["phast"] = mask(pc["column_3"].cast(pl.Int64), pc["column_4"].cast(pl.Int64), L)
    cc = read_noheader(os.path.join(DL, "GRCh38-cCREs.bed"), separator="\t", infer_schema_length=0).filter(
        pl.col("column_1") == c)
    a["ccre"] = mask(cc["column_2"].cast(pl.Int64), cc["column_3"].cast(pl.Int64), L)
    excl = a["phast"] | a["ccre"]
    for name, gd, ed in (("n1", 20_000, 500), ("n1s", 50_000, 2_000)):
        near_gene = mask(gs - gd, ge + gd, L)
        near_exon = mask(es - ed, ee + ed, L)
        a[name] = ((~near_gene) | (a["gene"] & ~near_exon)) & ~excl
    sd = ucsc(os.path.join(DL, "genomicSuperDups.txt.gz"), c, (2,))
    a["segdup"] = mask(sd["column_3"].cast(pl.Int64), sd["column_4"].cast(pl.Int64), L)
    ci = ucsc(os.path.join(DL, "cpgIslandExt.txt.gz"), c, (2,))
    a["cgi"] = mask(ci["column_3"].cast(pl.Int64), ci["column_4"].cast(pl.Int64), L)
    lc = read_noheader(LCR, separator="\t", infer_schema_length=0).filter(pl.col("column_1") == c)
    a["lcr"] = mask(lc["column_2"].cast(pl.Int64), lc["column_3"].cast(pl.Int64), L)
    rm = ucsc(os.path.join(DL, "rmsk.txt.gz"), c, (6,))
    rcls, rfam = rm["column_12"].to_numpy(), rm["column_13"].to_numpy()
    rs, re_ = rm["column_7"].cast(pl.Int64).to_numpy(), rm["column_8"].cast(pl.Int64).to_numpy()
    div = rm["column_3"].cast(pl.Int64).to_numpy()
    simple = np.isin(rcls, ["Simple_repeat", "Low_complexity"])
    a["simple"] = mask(rs[simple], re_[simple], L)
    te = np.zeros(L, np.int8)
    for code, sel in ((3, np.isin(rcls, ["LTR", "DNA", "SINE", "LINE", "Retroposon"])), (2, rfam == "L1"), (1, rfam == "Alu")):
        te[mask(rs[sel], re_[sel], L)] = code  # later codes overwrite: Alu and L1 over generic TE
    young = mask(rs[(div < 50) & np.isin(rcls, ["LTR", "DNA", "SINE", "LINE", "Retroposon"])],
                 re_[(div < 50) & np.isin(rcls, ["LTR", "DNA", "SINE", "LINE", "Retroposon"])], L)
    te[(te > 0) & young] += 4
    a["te"] = te
    # G4 (both strands) and alternating purine/pyrimidine runs, from the sequence
    s = np.array([65, 67, 71, 84, 78], np.uint8)[seq].tobytes().decode()
    g4 = np.zeros(L, bool)
    for pat in (r"(?:G{3,}[ACGTN]{1,7}){3,}G{3,}", r"(?:C{3,}[ACGTN]{1,7}){3,}C{3,}"):
        for m in re.finditer(pat, s):
            g4[m.start():m.end()] = True
    a["g4"] = g4
    pur = (seq == 0) | (seq == 2)
    valid = seq < 4
    alt = np.zeros(L, bool)
    alt[1:] = (pur[1:] != pur[:-1]) & valid[1:] & valid[:-1]
    # run of alternation covering >= 12 bases = >= 11 consecutive alternating steps
    idx = np.flatnonzero(np.diff(np.concatenate([[0], alt.astype(np.int8), [0]])))
    st, en = idx[::2], idx[1::2]
    sel = (en - st) >= 11
    a["zdna"] = mask(st[sel] - 1, en[sel], L)
    bw = pyBigWig.open(UMAP)
    u = np.nan_to_num(bw.values(c, 0, L, numpy=True).astype(np.float32)) if c in bw.chroms() else np.zeros(L, np.float32)
    if c not in bw.chroms():
        sys.exit(f"{c} missing from Umap bigWig")
    a["umap"] = np.where(u >= 1.0, 2, np.where(u >= 0.5, 1, 0)).astype(np.int8)
    log("annotations done")
    return a


def methylation(c, L):
    m = np.full(L, 255, np.uint8)
    df = read_noheader(METH, separator="\t", schema_overrides={"column_0": pl.String, "column_1": pl.Int64,
                       "column_2": pl.Int64, "column_3": pl.Int64}).filter(pl.col("column_1") == c)  # overrides use polars' 0-based names
    m[df["column_2"].to_numpy()] = np.clip(df["column_4"].to_numpy(), 0, 15).astype(np.uint8)  # BED start = 0-based pos
    return m


def variants(c):
    lf = pl.scan_parquet(BASE).select("locus", "alleles", "AC", "AN", "filters", "worst_csq").filter(
        pl.col("locus").str.starts_with(f"{c}:"))
    df = lf.collect(engine="streaming").with_columns(
        pl.col("locus").str.split(":").list.get(1).cast(pl.Int64).alias("pos"),
        pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 1).alias("r"),
        pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 2).alias("a"))
    n_all = df.height
    df = df.drop_nulls(["r", "a"])
    nulls = {k: int(df[k].null_count()) for k in ("AC", "AN", "filters")}
    if any(nulls.values()):
        sys.exit(f"nulls in base table columns for {c}: {nulls}")
    return df, n_all


CSQ_SYN = {"synonymous_variant"}
CSQ_MIS = {"missense_variant"}
CSQ_COD = {"stop_gained", "stop_lost", "start_lost", "splice_acceptor_variant", "splice_donor_variant", "frameshift_variant",
           "inframe_insertion", "inframe_deletion", "protein_altering_variant", "splice_region_variant",
           "splice_donor_5th_base_variant", "splice_donor_region_variant", "splice_polypyrimidine_tract_variant",
           "stop_retained_variant", "start_retained_variant", "incomplete_terminal_codon_variant", "coding_sequence_variant"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = f"chr{a.chrom}"
    os.makedirs(a.out, exist_ok=True)
    stats = {"chrom": c}
    log(f"{c} reading sequence")
    seq = read_chrom(c)
    L = len(seq)
    cov = np.load(os.path.join(D, "data", "cov", f"{c}.npz"))
    cov_med, cov10 = cov["med"], cov["o10"]
    assert len(cov_med) == L
    meth = methylation(c, L)
    ann = annotations(c, L, seq)
    # GC per 1 Mb
    blk = np.arange(L) // 1_000_000
    acgt = seq < 4
    gc = (seq == 1) | (seq == 2)
    nb = blk[-1] + 1
    gcf = np.bincount(blk, weights=gc, minlength=nb) / np.maximum(np.bincount(blk, weights=acgt, minlength=nb), 1)
    pl.DataFrame({"chrom": np.full(nb, a.chrom, np.int8), "block": np.arange(nb, dtype=np.int32),
                  "gc": gcf, "acgt": np.bincount(blk, weights=acgt, minlength=nb)}).write_parquet(
        os.path.join(a.out, f"{c}.gc1mb.parquet"))
    del blk, gc
    # variants
    log("variants")
    v, n_rec = variants(c)
    maxan = int(v["AN"].max())
    vpos = v["pos"].to_numpy() - 1
    vref = CODE[np.frombuffer("".join(v["r"].to_list()).encode(), np.uint8)]
    valt = CODE[np.frombuffer("".join(v["a"].to_list()).encode(), np.uint8)]
    ac, an = v["AC"].to_numpy(), v["AN"].to_numpy()
    passf = (v["filters"] == "PASS").to_numpy()
    ac0rec = ac == 0
    refmatch = seq[vpos] == vref
    stats["records"] = n_rec
    stats["records_snv"] = v.height
    stats["ref_mismatch"] = int((~refmatch).sum())
    if stats["ref_mismatch"] > 0.0001 * v.height:
        sys.exit(f"reference mismatch {stats['ref_mismatch']} of {v.height}: wrong FASTA or coordinates")
    keepv = refmatch
    v = v.filter(pl.Series(keepv))
    vpos, vref, valt = vpos[keepv], vref[keepv], valt[keepv]
    ac, an, passf, ac0rec = ac[keepv], an[keepv], passf[keepv], ac0rec[keepv]
    csqs = v["worst_csq"].fill_null("").to_numpy()
    csq = np.zeros(len(csqs), np.int8)
    csq[np.isin(csqs, list(CSQ_SYN))] = 1
    csq[np.isin(csqs, list(CSQ_MIS))] = 2
    csq[np.isin(csqs, list(CSQ_COD))] = 3
    # outcome per record: -1 excluded, 0, 1, 2
    vout = np.where(ac0rec, 0, np.where(ac == 1, 1, 2)).astype(np.int8)
    vout[(~ac0rec) & (~passf)] = -1
    lowan_pos = np.zeros(L, bool)
    lowan_pos[vpos[an < 0.8 * maxan]] = True
    stats["max_an"] = maxan
    stats["low_an_positions"] = int(lowan_pos.sum())
    # neighbour flag: PASS AC>0 SNV positions
    obs = np.zeros(L + 4, bool)
    obs[vpos[(ac > 0) & passf] + 2] = True
    # dnm
    dn = pl.read_parquet(os.path.join(D, "data", "tracks", "dnm.parquet")).filter(pl.col("chrom") == a.chrom)
    n_dn = dn.height
    dn = dn.filter(pl.col("ref").is_in(["A", "C", "G", "T"]) & pl.col("alt").is_in(["A", "C", "G", "T"]) & (pl.col("ref") != pl.col("alt")))
    stats["dnm_not_single_base"] = n_dn - dn.height
    dpos0 = dn["pos"].to_numpy().astype(np.int64) - 1
    dref = CODE[np.frombuffer("".join(dn["ref"].to_list()).encode(), np.uint8)]
    dok = (dpos0 >= 0) & (dpos0 < L)
    dok[dok] = seq[dpos0[dok]] == dref[dok]
    stats["dnm_rows"] = int(len(dpos0))
    stats["dnm_ref_mismatch"] = int((~dok).sum())
    dkey = dpos0[dok] * 4 + CODE[np.frombuffer("".join(dn["alt"].to_list()).encode(), np.uint8)][dok]
    dk, dcount = np.unique(dkey, return_counts=True)
    vkey = vpos.astype(np.int64) * 4 + valt
    order = np.argsort(vkey, kind="stable")
    vkey, vout, csq = vkey[order], vout[order], csq[order]
    if len(vkey) > 1 and (np.diff(vkey) == 0).any():
        sys.exit(f"duplicate (pos, alt) records in base table: {int((np.diff(vkey) == 0).sum())}")
    tss = ann["tss_sorted"]
    schema = None
    writer = None
    cnt = {"positions": 0, "callable": 0, "possible": 0, "excluded": 0, "written": 0, "singleton": 0, "ac2": 0, "dnm": 0}
    for st in range(3, L - 3, CHUNK):
        en = min(st + CHUNK, L - 3)
        p = np.arange(st, en)
        win = np.stack([seq[p + k] for k in (-3, -2, -1, 0, 1, 2, 3)], axis=1)
        ok = (win < 4).all(axis=1) & (cov10[p] >= 80) & ~lowan_pos[p]
        cnt["positions"] += len(p)
        cnt["callable"] += int(ok.sum())
        p, win = p[ok], win[ok]
        b = win[:, 3]
        fold = (b == 0) | (b == 2)  # A or G -> reverse complement
        fw = np.where(fold[:, None], COMP[win[:, ::-1]], win)
        centre = np.where(fw[:, 3] == 1, 0, 1)  # C0 T1 on folded strand
        fl = fw[:, [0, 1, 2, 4, 5, 6]].astype(np.int32)
        flank6 = (fl * (4 ** np.arange(6))).sum(axis=1)
        cpg = (fw[:, 3] == 1) & (fw[:, 4] == 2)
        mraw = meth[p]
        mcode = np.where(cpg, np.where(mraw == 255, 17, mraw), 16).astype(np.int8)
        flags = np.zeros(len(p), np.uint16)
        for bit, key in ((0, "n1"), (1, "n1s"), (2, "cgi"), (3, "phast"), (4, "ccre"), (5, "segdup"), (6, "lcr"),
                         (7, "simple"), (8, "g4"), (9, "zdna"), (11, "gene"), (12, "exon")):
            flags |= (ann[key][p].astype(np.uint16) << bit)
        nb_ = obs[p + 0] | obs[p + 1] | obs[p + 3] | obs[p + 4]  # obs index = pos0 + 2; neighbours at -2,-1,+1,+2
        flags |= (nb_.astype(np.uint16) << 10)
        j = np.searchsorted(tss, p)
        dist = np.minimum(np.abs(p - tss[np.clip(j - 1, 0, len(tss) - 1)]), np.abs(tss[np.clip(j, 0, len(tss) - 1)] - p)) \
            if len(tss) else np.full(len(p), 10 ** 9)
        tssb = np.digitize(dist, [1_000, 5_000, 20_000, 100_000]).astype(np.int8)
        cols = []
        for k in range(3):
            # k-th alternative base on the folded strand, in ACGT order excluding the centre
            others = np.array([[0, 2, 3], [0, 1, 2]])[centre]  # C: A,G,T ; T: A,C,G
            alt_f = others[:, k]
            alt_fwd = np.where(fold, COMP[alt_f], alt_f)
            key = p.astype(np.int64) * 4 + alt_fwd
            i = np.searchsorted(vkey, key)
            i2 = np.clip(i, 0, len(vkey) - 1)
            hit = (i < len(vkey)) & (vkey[i2] == key)
            out = np.where(hit, vout[i2], 0).astype(np.int8)
            cs = np.where(hit & (out > 0), csq[i2], -1).astype(np.int8)
            dnmc = np.zeros(len(key), np.int8)
            if len(dk):
                di = np.searchsorted(dk, key)
                di2 = np.clip(di, 0, len(dk) - 1)
                dh = (di < len(dk)) & (dk[di2] == key)
                dnmc[dh] = np.minimum(dcount[di2[dh]], 127)
            keep = out >= 0
            cnt["possible"] += len(p)
            cnt["excluded"] += int((~keep).sum())
            ctx = ((flank6 * 2 + centre) * 3 + k).astype(np.int16)
            cols.append(pa.table({
                "pos": pa.array((p[keep] + 1).astype(np.int32)), "ctx": pa.array(ctx[keep]), "meth": pa.array(mcode[keep]),
                "outcome": pa.array(out[keep]), "dnm": pa.array(dnmc[keep]), "csq": pa.array(cs[keep]),
                "cov_med": pa.array(cov_med[p][keep]), "cov10": pa.array(cov10[p][keep]), "flags": pa.array(flags[keep]),
                "te": pa.array(ann["te"][p][keep]), "umap": pa.array(ann["umap"][p][keep]), "tss": pa.array(tssb[keep])}))
            cnt["written"] += int(keep.sum())
            cnt["singleton"] += int((out[keep] == 1).sum())
            cnt["ac2"] += int((out[keep] == 2).sum())
            cnt["dnm"] += int(dnmc[keep].sum())
        t = pa.concat_tables(cols).sort_by([("pos", "ascending"), ("ctx", "ascending")])
        if writer is None:
            writer = pq.ParquetWriter(os.path.join(a.out, f"{c}.parquet"), t.schema, compression="zstd")
        writer.write_table(t, row_group_size=2_000_000)
        log(f"{c} {en:,}/{L:,} written {cnt['written']:,}")
    writer.close()
    stats.update(cnt)
    stats["dnm_sites_in_table"] = int(len(dk))
    with open(os.path.join(a.out, f"{c}.json"), "w") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
