#!/usr/bin/env python3
"""Extra per-SNV features for the C5 family of models, written as a side table next to the feature table (same rows, same order).

Input  <feat>/chr{N}.parquet and <feat>/sample_chr{N}.parquet (features.py; only pos, sub6, n1, outcome are read),
       GRCh38 FASTA (+ strand reference base), and data files read in place (never written):
       Ensembl EPO ancestor (imaps_exact/data/homo_sapiens_ancestor_GRCh38/homo_sapiens_ancestor_{N}.fa; 0-based index = pos - 1,
         as imaps_exact ie_extract.py; upper case = high confidence, lower case = low; '.', '-', 'N' = no call),
       LCRFromHengHg38.txt (gnomAD's Heng Li LCRs, BED 0-based half-open; imaps_exact's fit filter. Not the same file as build_sites.py
         flag 6 / tech, which is btu356_LCR-hs38.bed, 228 Mb vs 70 Mb),
       GENCODE v49 genes (data/dl/gencode.v49.annotation.gtf.gz, every 'gene' record, all gene types) and GTEx v8 median testis TPM
         (matched by Ensembl gene ID without version, max over duplicate IDs, missing -> 0, as imaps_exact / strand_phat).
Output <feat>_x/chr{N}.parquet and <feat>_x/sample_chr{N}.parquet: pos, sub6 (row check), anc, lcr, gstate, testis, gtest, gtest6;
       <feat>_x/chr{N}.json: level counts over all rows and N1 rows, and checks.
Codes
  anc    0 ref = ancestral (hc), 1 ref = ancestral (lc), 2 alt = ancestral (hc), 3 alt = ancestral (lc), 4 third base (ancestral is
         neither ref nor alt, hc or lc), 5 no call
  lcr    1 inside a LCRFromHengHg38 interval
  gstate 0 no gene, 1 coding, 2 template, 3 multi-gene (>= 2 GENCODE v49 genes, either strand). Coding / template as imaps_exact
         (strand_phat build_strata.py tx_strand, ie_backoff.py same_strand): the reference base folded to A or C lies on the gene's
         coding (sense) strand -> coding, else template. Our sub6 folds to C or T, so for C:G sites (sub6 0-2) 'coding' means our
         folded C is on the coding strand; for T:A sites (sub6 3-5) it means the A (complement of our folded T) is on the coding
         strand. With gtest6 (x sub6) the fit does not depend on this convention (a relabelling within each sub6 class).
  testis 0 none / multi-gene, else GTEx v8 testis TPM of the single gene: 1 < 1, 2 1-10, 3 10-50, 4 >= 50
  gtest  0 no gene, 1 multi-gene, 2-5 coding x testis 1-4, 6-9 template x testis 1-4
  gtest6 gtest * 6 + sub6 (0..59)
Also provides the reader helpers used by fit_model.py and apply_eval.py (side_path, attach, read_with_x, AlignedSide).
"""
import argparse
import gzip
import json
import os

import numpy as np
import polars as pl
import pyarrow.parquet as pq

D = os.path.dirname(os.path.abspath(__file__))
IED = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/data"
ANC = os.path.join(IED, "homo_sapiens_ancestor_GRCh38", "homo_sapiens_ancestor_{}.fa")
LCR = os.path.join(IED, "LCRFromHengHg38.txt")
GTF = os.path.join(D, "data", "dl", "gencode.v49.annotation.gtf.gz")
GTEX = "/g/data/jb96/References_and_Databases/gtex/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
FASTA = "/g/data/jb96/References_and_Databases/Homo_sapiens_assembly38.fasta/Homo_sapiens_assembly38.fasta"
XCOLS = ["anc", "lcr", "gstate", "testis", "gtest", "gtest6"]
NLEV = {"anc": 6, "lcr": 2, "gstate": 4, "testis": 5, "gtest": 10, "gtest6": 60}
B2C = np.full(256, 4, np.int8)
for _i, _b in enumerate(b"ACGT"):
    B2C[_b] = _i
    B2C[_b + 32] = _i
OTHERS = np.array([[0, 2, 3], [0, 1, 2]], np.int8)   # folded alt index -> base code (A0 C1 G2 T3), centre C / centre T


# ---------------------------------------------------------------- reader helpers (fit_model.py, apply_eval.py)
def side_path(main_path):
    """work/feat/chr1.parquet -> work/feat_x/chr1.parquet (also for sample_ files and test dirs)."""
    d, b = os.path.split(os.path.abspath(main_path))
    return os.path.join(d + "_x", b)


def attach(df, side, cols):
    """hstack side columns onto df after checking the row alignment (pos and sub6 equal row by row)."""
    if side.height != df.height:
        raise SystemExit(f"side table rows {side.height} != feature rows {df.height}")
    if not (side["pos"].to_numpy() == df["pos"].to_numpy()).all() or not (side["sub6"].to_numpy() == df["sub6"].to_numpy()).all():
        raise SystemExit("side table pos / sub6 do not match the feature table row by row")
    return df.hstack(side.select(cols))


def read_with_x(path, cols):
    """read one feature parquet and attach side columns cols (fit_model.py)."""
    df = pl.read_parquet(path)
    return attach(df, pl.read_parquet(side_path(path), columns=["pos", "sub6"] + cols), cols)


class AlignedSide:
    """Yields side-table rows in step with a main-table batch iterator whose batch sizes may differ (apply_eval.py)."""

    def __init__(self, path, cols, batch_size):
        self.cols = ["pos", "sub6"] + cols
        self.it = pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=self.cols)
        self.buf = None

    def take(self, n):
        parts, have = [], 0
        while have < n:
            if self.buf is None or self.buf.height == 0:
                nxt = next(self.it, None)
                if nxt is None:
                    raise SystemExit("side table has fewer rows than the feature table")
                self.buf = pl.from_arrow(nxt)
            k = min(n - have, self.buf.height)
            parts.append(self.buf.slice(0, k))
            self.buf = self.buf.slice(k)
            have += k
        return pl.concat(parts)

    def finish(self):
        """call after the main iterator is exhausted: the side table must have no rows left."""
        if (self.buf is not None and self.buf.height) or next(self.it, None) is not None:
            raise SystemExit("side table has more rows than the feature table")


# ---------------------------------------------------------------- build
def read_fasta_chrom(path, name):
    """one sequence of a .fai-indexed FASTA as a uint8 array (case kept)."""
    idx = {}
    for line in open(path + ".fai"):
        p = line.split("\t")
        idx[p[0]] = (int(p[1]), int(p[2]), int(p[3]), int(p[4]))
    ln, off, lb, lw = idx[name]
    nbytes = ln + ((ln + lb - 1) // lb) * (lw - lb)
    with open(path, "rb") as f:
        f.seek(off)
        a = np.frombuffer(f.read(nbytes), np.uint8)
    a = a[(a != 10) & (a != 13)][:ln]
    assert len(a) == ln, (name, len(a), ln)
    return a


def read_ancestor(chrom):
    with open(ANC.format(chrom), "rb") as f:
        head = f.readline()
        a = np.frombuffer(f.read(), np.uint8)
    return head.decode().strip(), a[(a != 10) & (a != 13)]


def lcr_intervals(c):
    df = pl.read_csv(LCR, has_header=False, separator="\t", infer_schema_length=0, new_columns=["c", "s", "e"])
    df = df.filter(pl.col("c") == c)
    s = df["s"].cast(pl.Int64).to_numpy()
    e = df["e"].cast(pl.Int64).to_numpy()
    o = np.argsort(s, kind="stable")
    return s[o], np.maximum.accumulate(e[o]) if len(e) else e


def in_iv(iv, p0):
    s, e = iv
    out = np.zeros(len(p0), bool)
    if len(s) == 0:
        return out
    i = np.searchsorted(s, p0, side="right") - 1
    ok = i >= 0
    out[ok] = p0[ok] < e[i[ok]]
    return out


def genes(c):
    """GENCODE v49 gene records on chromosome c: 0-based start, end (half-open), plus strand flag, GTEx v8 testis TPM (0 if missing)."""
    rows = []
    with gzip.open(GTF, "rt") as f:
        for line in f:
            if not line.startswith(c + "\t"):
                continue
            x = line.split("\t", 9)
            if x[2] != "gene":
                continue
            gid = x[8].split('gene_id "', 1)[1].split('"', 1)[0].split(".", 1)[0]
            rows.append((gid, int(x[3]) - 1, int(x[4]), x[6]))
    g = pl.DataFrame(rows, schema=["gid", "s", "e", "strand"], orient="row").unique("gid", keep="first", maintain_order=True)
    gt = pl.read_csv(GTEX, separator="\t", skip_rows=2, columns=["Name", "Testis"]).with_columns(
        pl.col("Name").str.split(".").list.first().alias("gid")).group_by("gid").agg(pl.col("Testis").max())
    g = g.join(gt, on="gid", how="left")
    return g


class GeneIndex:
    """coverage counts at 0-based positions by prefix counts over sorted starts / ends (no per-base arrays)."""

    def __init__(self, g):
        self.n = len(g)
        s, e = g["s"].to_numpy(), g["e"].to_numpy()
        plus = (g["strand"].to_numpy() == "+").astype(np.int64)
        idx = np.arange(self.n, dtype=np.int64)
        self.tpm = g["Testis"].fill_null(0.0).to_numpy().astype(float)
        self.tpm_missing = g["Testis"].is_null().to_numpy()
        self.plus = plus
        os_, oe = np.argsort(s, kind="stable"), np.argsort(e, kind="stable")
        self.ss, self.es = s[os_], e[oe]
        self.cp_s = np.concatenate([[0], np.cumsum(plus[os_])])
        self.cp_e = np.concatenate([[0], np.cumsum(plus[oe])])
        self.ci_s = np.concatenate([[0], np.cumsum(idx[os_])])
        self.ci_e = np.concatenate([[0], np.cumsum(idx[oe])])

    def query(self, p0):
        """returns (number of covering genes, number on +, index of the single covering gene or -1)."""
        a = np.searchsorted(self.ss, p0, side="right")   # starts <= p0
        b = np.searchsorted(self.es, p0, side="right")   # ends <= p0 (end exclusive -> gene no longer covers p0)
        n = a - b
        npl = self.cp_s[a] - self.cp_e[b]
        gi = np.where(n == 1, self.ci_s[a] - self.ci_e[b], -1)
        return n, npl, gi


def code(pos, sub6, ref, aseq, lcr_iv, gix):
    p0 = pos.astype(np.int64) - 1
    sub6 = sub6.astype(np.int64)
    centre = sub6 // 3                      # 0 C, 1 T (folded, pyrimidine)
    rp = B2C[ref[p0]]                       # + strand reference base code
    fref = np.where(centre == 0, 1, 3)
    flip = rp != fref                       # folded strand is the - strand
    bad = flip & (rp != 3 - fref)
    falt = OTHERS[centre, sub6 % 3].astype(np.int64)
    altp = np.where(flip, 3 - falt, falt)
    inr = p0 < len(aseq)
    ab = np.where(inr, aseq[np.clip(p0, 0, len(aseq) - 1)], ord("."))
    ac = B2C[ab].astype(np.int64)
    lc = (ab >= 97) & (ac < 4)
    anc = np.where(ac == 4, 5, np.where(ac == rp, np.where(lc, 1, 0), np.where(ac == altp, np.where(lc, 3, 2), 4)))
    lcr = in_iv(lcr_iv, p0)
    n, npl, gi = gix.query(p0)
    ac_plus = (rp == 0) | (rp == 1)         # imaps_exact's folded base (A or C) is on the + strand
    gplus = npl == 1
    gstate = np.where(n == 0, 0, np.where(n >= 2, 3, np.where(ac_plus == gplus, 1, 2)))
    tpm = np.where(gi >= 0, gix.tpm[np.maximum(gi, 0)], 0.0)
    tl = np.searchsorted([1, 10, 50], tpm, side="right") + 1
    testis = np.where((gstate == 1) | (gstate == 2), tl, 0)
    gtest = np.where(gstate == 0, 0, np.where(gstate == 3, 1, np.where(gstate == 1, 1 + testis, 5 + testis)))
    tmiss = (gi >= 0) & gix.tpm_missing[np.maximum(gi, 0)]
    chk = {"ref_fold_mismatch": int(bad.sum()), "anc_called": int((ac < 4).sum()),
           "anc_eq_ref_called": int(((ac < 4) & (ac == rp)).sum()), "single_gene_tpm_missing": int(tmiss.sum())}
    i8 = lambda x: x.astype(np.int8)
    out = pl.DataFrame({"pos": pos, "sub6": sub6.astype(np.int16), "anc": i8(anc), "lcr": i8(lcr), "gstate": i8(gstate),
                        "testis": i8(testis), "gtest": i8(gtest), "gtest6": (gtest * 6 + sub6).astype(np.int16)})
    return out, chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", type=int, required=True)
    ap.add_argument("--feat", default=os.path.join(D, "work", "feat"))
    ap.add_argument("--slice", type=int, default=20_000_000)
    a = ap.parse_args()
    c = f"chr{a.chrom}"
    outd = os.path.abspath(a.feat) + "_x"
    os.makedirs(outd, exist_ok=True)
    ref = read_fasta_chrom(FASTA, c)
    head, aseq = read_ancestor(a.chrom)
    if len(aseq) != len(ref):
        raise SystemExit(f"ancestor length {len(aseq)} != reference {len(ref)} ({head})")
    lcr_iv = lcr_intervals(c)
    if len(lcr_iv[0]) == 0:
        raise SystemExit(f"no LCR intervals for {c} in {LCR}")
    g = genes(c)
    gix = GeneIndex(g)
    rep = {"chrom": c, "ancestor_header": head, "genes": gix.n, "genes_tpm_missing": int(gix.tpm_missing.sum()),
           "lcr_intervals": int(len(lcr_iv[0]))}
    for kind in ("", "sample_"):
        src = os.path.join(a.feat, f"{kind}{c}.parquet")
        pf = pq.ParquetFile(src)
        tmp = os.path.join(outd, f"{kind}{c}.parquet.tmp")
        w = None
        cnt = {"rows": 0, "n1": 0}
        lev = {k: {"all": np.zeros(NLEV[k], np.int64), "n1": np.zeros(NLEV[k], np.int64), "n1obs": np.zeros(NLEV[k], np.int64),
                   "n1single": np.zeros(NLEV[k], np.int64)} for k in ("anc", "lcr", "gstate", "testis", "gtest")}
        chks = {}
        for batch in pf.iter_batches(batch_size=a.slice, columns=["pos", "sub6", "n1", "outcome"]):
            s = pl.from_arrow(batch)
            out, chk = code(s["pos"].to_numpy(), s["sub6"].to_numpy(), ref, aseq, lcr_iv, gix)
            for k, v in chk.items():
                chks[k] = chks.get(k, 0) + v
            n1 = s["n1"].to_numpy() == 1
            y = s["outcome"].to_numpy()
            for k in lev:
                v = out[k].to_numpy().astype(np.int64)
                for sel, m in (("all", slice(None)), ("n1", n1), ("n1obs", n1 & (y > 0)), ("n1single", n1 & (y == 1))):
                    lev[k][sel] += np.bincount(v[m], minlength=NLEV[k])
            cnt["rows"] += out.height
            cnt["n1"] += int(n1.sum())
            t = out.to_arrow()
            if w is None:
                w = pq.ParquetWriter(tmp, t.schema, compression="zstd")
            w.write_table(t, row_group_size=2_000_000)
        if w is None:
            raise SystemExit(f"{src}: no rows")
        w.close()
        bad = None
        if cnt["rows"] != pf.metadata.num_rows:
            bad = f"{src}: wrote {cnt['rows']} rows of {pf.metadata.num_rows}"
        elif chks.get("ref_fold_mismatch", 0):
            bad = f"{src}: {chks['ref_fold_mismatch']} rows whose sub6 centre disagrees with the reference base"
        if bad:
            os.remove(tmp)
            raise SystemExit(bad)
        os.replace(tmp, os.path.join(outd, f"{kind}{c}.parquet"))
        rep[kind or "full"] = {**cnt, **chks, "levels": {k: {s_: v.tolist() for s_, v in d.items()} for k, d in lev.items()}}
        print(c, kind or "full", cnt, chks, flush=True)
    with open(os.path.join(outd, f"{c}.json"), "w") as fh:
        json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    main()
