#!/usr/bin/env python3
"""Exon-distance, CpG-accessibility and region columns for C10, written into a new feature root so that fit_model.py,
apply_eval.py and features_x.py run unchanged (side-table lookup is <feat dir>_x/<file>).

  build_featr.py --chrom N [--feat work/featq] [--root work/featr]

Input  <feat>/{,sample_}chr{N}.parquet (pos, sub6, tcls, dnase6, h3k9_6, n1, outcome read), <feat>_x/{,sample_}chr{N}.parquet
       (all columns), GENCODE v49 (data/dl/gencode.v49.annotation.gtf.gz; 1-based inclusive, same coordinates as pos).
Output <root>/{,sample_}chr{N}.parquet: symlinks to the real files behind <feat> (nothing copied);
       <root>_x/{,sample_}chr{N}.parquet: the <feat>_x columns plus exd6, cgacc, reg10; <root>_x/chr{N}.json: level counts.
Codes
  exd    0 not in a gene (gstate 0), 1 in an exon of any GENCODE v49 transcript, else distance to the nearest such exon:
         2 <= 200 bp, 3 201-1,000, 4 1,001-5,000, 5 > 5,000.   exd6 = exd * 6 + sub6 (0..35)
  cgacc  0 not a CpG transition (tcls != 0), else 1 + (dnase6 // 6) * 2 + h3k9_6 // 6 (DNase x H3K9me3 within CpG transitions)
  reg10  first match of: 1 CDS (incl. stop codon), 2 5' UTR, 3 3' UTR, 4 lncRNA exon (Ensembl_canonical transcripts for 1-4), 5 other exon (any
         transcript), 6 promoter (Ensembl_canonical TSS +-1 kb), 7-10 intronic (in a gene) with exd 2-5, 0 the rest (intergenic)
"""
import argparse
import gzip
import json
import os
import re

import numpy as np
import polars as pl
import pyarrow.parquet as pq

import features_x

D = os.path.dirname(os.path.abspath(__file__))
GTF = os.path.join(D, "data", "dl", "gencode.v49.annotation.gtf.gz")
NEW = {"exd6": 36, "cgacc": 5, "reg10": 11}


def gene_maps(c, L):
    """per-position exonic mask (any transcript), reg10 code for 1-6, and merged exon intervals."""
    tx = {}
    with gzip.open(GTF, "rt") as fh:
        for line in fh:
            if not line.startswith(c + "\t"):
                continue
            f = line.split("\t")
            if f[2] not in ("transcript", "exon", "CDS", "UTR", "stop_codon"):
                continue
            t = re.search(r'transcript_id "([^"]+)', f[8]).group(1)
            r = tx.setdefault(t, {"strand": f[6], "canon": "Ensembl_canonical" in f[8], "exon": [], "CDS": [], "UTR": [], "stop_codon": [],
                                  "type": re.search(r'transcript_type "([^"]+)', f[8]).group(1)})
            if f[2] == "transcript":
                r["span"] = (int(f[3]), int(f[4]))
            else:
                r[f[2]].append((int(f[3]), int(f[4])))
    exon = np.zeros(L + 1, bool)
    code = np.zeros(L + 1, np.int8)   # lower code wins: fill from the lowest priority up
    ivs = []
    for r in tx.values():
        for a, b in r["exon"]:
            exon[a:b + 1] = True
            ivs.append((a, b))
    canon = [r for r in tx.values() if r["canon"]]
    for r in canon:
        tss = r["span"][0] if r["strand"] == "+" else r["span"][1]
        code[max(tss - 1000, 1):tss + 1001] = 6
    code[exon] = 5
    for r in canon:
        if r["type"] == "lncRNA":
            for a, b in r["exon"]:
                code[a:b + 1] = 4
    for r in canon:
        if not r["CDS"]:
            continue
        lo, hi = min(a for a, _ in r["CDS"]), max(b for _, b in r["CDS"])
        plus = r["strand"] == "+"
        for a, b in r["UTR"]:
            u = 2 if ((b < lo) if plus else (a > hi)) else 3
            code[a:b + 1] = np.where((code[a:b + 1] == 0) | (code[a:b + 1] > u), u, code[a:b + 1])
    for r in canon:
        for a, b in r["CDS"] + r["stop_codon"]:   # GENCODE CDS excludes the stop codon
            code[a:b + 1] = 1
    ivs.sort()
    st, en = [], []
    for a, b in ivs:
        if st and a <= en[-1] + 1:
            en[-1] = max(en[-1], b)
        else:
            st.append(a)
            en.append(b)
    return exon, code, np.array(st, np.int64), np.array(en, np.int64), len(tx), len(canon)


def exon_dist(p, st, en):
    """distance from each position to the nearest merged exon interval (0 inside one)."""
    i = np.searchsorted(st, p, side="right")   # st[i-1] <= p < st[i]
    prev_end = np.where(i > 0, en[np.maximum(i - 1, 0)], -10**12)
    next_st = np.where(i < len(st), st[np.minimum(i, len(st) - 1)], 10**12)
    return np.where(p <= prev_end, 0, np.minimum(p - prev_end, next_st - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", type=int, required=True)
    ap.add_argument("--feat", default=os.path.join(D, "work", "featq"))
    ap.add_argument("--root", default=os.path.join(D, "work", "featr"))
    ap.add_argument("--slice", type=int, default=20_000_000)
    a = ap.parse_args()
    c = f"chr{a.chrom}"
    feat, root = os.path.abspath(a.feat), os.path.abspath(a.root)
    if root == feat:
        raise SystemExit("--root must differ from --feat")
    outd = root + "_x"
    os.makedirs(root, exist_ok=True)
    os.makedirs(outd, exist_ok=True)
    for kind in ("", "sample_"):
        src = os.path.realpath(os.path.join(feat, f"{kind}{c}.parquet"))
        link = os.path.join(root, f"{kind}{c}.parquet")
        if os.path.islink(link) or os.path.exists(link):
            if os.path.realpath(link) != src:
                raise SystemExit(f"{link} exists and does not point to {src}")
        else:
            os.symlink(src, link)
    xin = os.path.join(feat + "_x", f"{c}.parquet")
    side_cols = [k for k in pq.ParquetFile(xin).schema_arrow.names if k not in ("pos", "sub6")]
    L = int(pq.read_table(os.path.join(feat, f"{c}.parquet"), columns=["pos"])["pos"].to_numpy().max()) + 2000
    exon, code, st, en, ntx, ncanon = gene_maps(c, L)
    rep = {"chrom": c, "feat": feat, "transcripts": ntx, "canonical": ncanon, "exon_bp": int(exon.sum())}
    for kind in ("", "sample_"):
        src = os.path.join(feat, f"{kind}{c}.parquet")
        pf = pq.ParquetFile(src)
        side = features_x.AlignedSide(features_x.side_path(src), side_cols, a.slice)
        tmp = os.path.join(outd, f"{kind}{c}.parquet.tmp")
        w = None
        rows, bad = 0, 0
        cnt = {f"{k}_{s}": np.zeros(n, np.int64) for k, n in NEW.items() for s in ("all", "n1", "n1obs")}
        for batch in pf.iter_batches(batch_size=a.slice, columns=["pos", "sub6", "tcls", "dnase6", "h3k9_6", "n1", "outcome"]):
            df = features_x.attach(pl.from_arrow(batch), side.take(batch.num_rows), side_cols)
            bad += sum(df[k].null_count() for k in ("gstate", "tcls", "dnase6", "h3k9_6", "sub6"))
            p = df["pos"].to_numpy().astype(np.int64)
            sub6 = df["sub6"].to_numpy().astype(np.int64)
            gene = df["gstate"].to_numpy() > 0
            dist = exon_dist(p, st, en)
            bad += int((exon[p] != (dist == 0)).sum()) + int((exon[p] & ~gene).sum())
            exd = np.select([~gene, dist == 0, dist <= 200, dist <= 1000, dist <= 5000], [0, 1, 2, 3, 4], 5)
            dn, hk = df["dnase6"].to_numpy() // 6, df["h3k9_6"].to_numpy() // 6
            bad += int(((dn > 1) | (hk > 1)).sum())
            cg = np.where(df["tcls"].to_numpy() == 0, 1 + dn * 2 + hk, 0)
            r10 = code[p].astype(np.int64)
            r10 = np.where(r10 > 0, r10, np.where(gene & (exd >= 2), exd + 5, 0))
            new = {"exd6": (exd * 6 + sub6).astype(np.int8), "cgacc": cg.astype(np.int8), "reg10": r10.astype(np.int8)}
            n1 = df["n1"].to_numpy() == 1
            y = df["outcome"].to_numpy()
            for k, v in new.items():
                for s, m in (("all", slice(None)), ("n1", n1), ("n1obs", n1 & (y > 0))):
                    cnt[f"{k}_{s}"] += np.bincount(v[m].astype(np.int64), minlength=NEW[k])
            t = df.select(["pos", "sub6"] + side_cols).with_columns(*[pl.Series(k, v) for k, v in new.items()]).to_arrow()
            if w is None:
                w = pq.ParquetWriter(tmp, t.schema, compression="zstd")
            w.write_table(t, row_group_size=2_000_000)
            rows += df.height
        side.finish()
        if w is None:
            raise SystemExit(f"{src}: no rows")
        w.close()
        if rows != pf.metadata.num_rows or bad:
            os.remove(tmp)
            raise SystemExit(f"{src}: rows {rows} of {pf.metadata.num_rows}, check failures {bad}")
        os.replace(tmp, os.path.join(outd, f"{kind}{c}.parquet"))
        rep[kind or "full"] = {"rows": rows, **{k: v.tolist() for k, v in cnt.items()}}
        print(c, kind or "full", rows, "rows; reg10", cnt["reg10_all"].tolist(), "; exd6 N1 obs by exd",
              cnt["exd6_n1obs"].reshape(6, 6).sum(1).tolist(), flush=True)
    with open(os.path.join(outd, f"{c}.json"), "w") as fh:
        json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    main()
