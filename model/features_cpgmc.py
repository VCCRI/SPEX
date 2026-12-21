#!/usr/bin/env python3
"""C5i: explicit CpG-transition interaction column cpgmc, written into a new feature root so that fit_model.py, apply_eval.py and
features_x.py run unchanged (their side-table lookup is <feat dir>_x/<file>).

  features_cpgmc.py --chrom N [--feat work/feat] [--root work/featq]

Input  <feat>/{,sample_}chr{N}.parquet (features.py; pos, sub6, tcls, methx, cgi6 read) and the side table
       <feat>_x/{,sample_}chr{N}.parquet (features_x.py; all columns).
Output <root>/{,sample_}chr{N}.parquet: symlinks to the <feat> files (same rows, nothing copied);
       <root>_x/{,sample_}chr{N}.parquet: the side columns (pos, sub6, anc, lcr, gstate, testis, gtest, gtest6) plus cpgmc;
       <root>_x/chr{N}.json: cpgmc level counts (all, N1, N1 observed, N1 singletons) and coding checks.
Row alignment: pos and sub6 of the side table are checked against the feature table row by row (features_x.attach).

cpgmc (0..102): 0 for every site that is not a CpG transition (tcls != 0). For CpG C>T (tcls == 0):
  cpgmc = 1 + mlev * 6 + isl * 3 + anc3
  mlev = methx // 3, 0..16: gnomAD methylation score 0-15, 16 = CpG with no methylation score (features.py methx coding)
  isl  = cgi6 // 12: 1 inside a UCSC CpG island (build_sites flag bit 2), 0 outside
  anc3 = 0 ref is ancestral (anc 0, 1: EPO high or low confidence), 1 alt is ancestral (anc 2, 3), 2 other (anc 4 third base,
         5 no call)
The fitted model has methx, cgi6 and anc main effects already; cpgmc adds the three-way interaction within CpG transitions,
ridge-shrunk toward those main effects.
"""
import argparse
import json
import os

import numpy as np
import polars as pl
import pyarrow.parquet as pq

import features_x

D = os.path.dirname(os.path.abspath(__file__))
NLEV = 103
SIDE = ["anc", "lcr", "gstate", "testis", "gtest", "gtest6"]


def cpgmc(tcls, methx, cgi6, anc):
    tcls, methx, cgi6, anc = (np.asarray(x).astype(np.int64) for x in (tcls, methx, cgi6, anc))
    t0 = tcls == 0
    # coding checks: a CpG transition has methx = meth * 3 + 2 (< 51) and cgi6 with cpg bit set and sub6 = 2 (C>T)
    bad = int((t0 & ((methx >= 51) | (methx % 3 != 2) | (cgi6 % 12 != 8))).sum())
    bad += int((~t0 & (methx < 51) & (methx % 3 == 2)).sum())   # CpG C>T not marked tcls 0
    bad += int(((anc < 0) | (anc > 5)).sum())
    mlev = methx // 3
    isl = cgi6 // 12
    anc3 = np.where(anc <= 1, 0, np.where(anc <= 3, 1, 2))
    out = np.where(t0, 1 + mlev * 6 + isl * 3 + anc3, 0)
    return out.astype(np.int16), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", type=int, required=True)
    ap.add_argument("--feat", default=os.path.join(D, "work", "feat"))
    ap.add_argument("--root", default=os.path.join(D, "work", "featq"))
    ap.add_argument("--slice", type=int, default=20_000_000)
    a = ap.parse_args()
    c = f"chr{a.chrom}"
    feat, root = os.path.abspath(a.feat), os.path.abspath(a.root)
    if root == feat:
        raise SystemExit("--root must differ from --feat")
    outd = root + "_x"
    os.makedirs(root, exist_ok=True)
    os.makedirs(outd, exist_ok=True)
    rep = {"chrom": c, "feat": feat, "levels": "1 + (methx // 3) * 6 + (cgi6 // 12) * 3 + anc3 for tcls == 0, else 0"}
    for kind in ("", "sample_"):   # links first, so a wrong existing link stops before any side file is written
        src = os.path.join(feat, f"{kind}{c}.parquet")
        link = os.path.join(root, f"{kind}{c}.parquet")
        if os.path.islink(link) or os.path.exists(link):
            if os.path.realpath(link) != os.path.realpath(src):
                raise SystemExit(f"{link} exists and does not point to {src}")
        else:
            os.symlink(src, link)
    for kind in ("", "sample_"):
        src = os.path.join(feat, f"{kind}{c}.parquet")
        pf = pq.ParquetFile(src)
        side = features_x.AlignedSide(features_x.side_path(src), SIDE, a.slice)
        tmp = os.path.join(outd, f"{kind}{c}.parquet.tmp")
        w = None
        rows, bad = 0, 0
        cnt = {k: np.zeros(NLEV, np.int64) for k in ("all", "n1", "n1obs", "n1single")}
        for batch in pf.iter_batches(batch_size=a.slice, columns=["pos", "sub6", "tcls", "methx", "cgi6", "n1", "outcome"]):
            df = pl.from_arrow(batch)
            df = features_x.attach(df, side.take(df.height), SIDE)
            v, b = cpgmc(df["tcls"], df["methx"], df["cgi6"], df["anc"])
            bad += b
            n1 = df["n1"].to_numpy() == 1
            y = df["outcome"].to_numpy()
            vi = v.astype(np.int64)
            for k, m in (("all", slice(None)), ("n1", n1), ("n1obs", n1 & (y > 0)), ("n1single", n1 & (y == 1))):
                cnt[k] += np.bincount(vi[m], minlength=NLEV)
            t = df.select(["pos", "sub6"] + SIDE).with_columns(pl.Series("cpgmc", v)).to_arrow()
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
            raise SystemExit(f"{src}: rows {rows} of {pf.metadata.num_rows}, coding check failures {bad}")
        os.replace(tmp, os.path.join(outd, f"{kind}{c}.parquet"))
        rep[kind or "full"] = {"rows": rows, "coding_check_failures": bad, **{k: v.tolist() for k, v in cnt.items()}}
        print(c, kind or "full", rows, "rows; CpG transitions", int(cnt["all"][1:].sum()), "; N1 obs", int(cnt["n1obs"][1:].sum()),
              flush=True)
    with open(os.path.join(outd, f"{c}.json"), "w") as fh:
        json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    main()
