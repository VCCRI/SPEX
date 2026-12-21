#!/usr/bin/env python3
"""Joint de novo fit: de novo sample over all sites, for fit_model.py --dn-data.

  build_dnsample.py --chrom N [--root work/featr] [--frac 0.0005]

Input  <root>/chr{N}.parquet and its side table <root>_x/chr{N}.parquet (build_featr.py).
Output <root>/dnsample_chr{N}.parquet (all feature columns plus u) and <root>_x/dnsample_chr{N}.parquet (side columns), same rows:
       every row with dnm > 0, plus a uniform random sample of all rows (u = 1, fraction --frac, seed fixed per chromosome).
       A de novo row that is also drawn has u = 1 and keeps its dnm count.
"""
import argparse
import json
import os

import numpy as np
import polars as pl
import pyarrow.parquet as pq

import features_x

D = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", type=int, required=True)
    ap.add_argument("--root", default=os.path.join(D, "work", "featr"))
    ap.add_argument("--frac", type=float, default=0.0005)
    ap.add_argument("--slice", type=int, default=20_000_000)
    a = ap.parse_args()
    c = f"chr{a.chrom}"
    src = os.path.join(a.root, f"{c}.parquet")
    side_src = features_x.side_path(src)
    side_cols = [k for k in pq.ParquetFile(side_src).schema_arrow.names if k not in ("pos", "sub6")]
    pf = pq.ParquetFile(src)
    side = features_x.AlignedSide(side_src, side_cols, a.slice)
    rng = np.random.default_rng(20261206 + a.chrom)
    mains, sides = [], []
    for batch in pf.iter_batches(batch_size=a.slice):
        df = pl.from_arrow(batch)
        x = side.take(df.height)
        df = features_x.attach(df, x, [])
        u = rng.random(df.height) < a.frac
        keep = u | (df["dnm"].to_numpy() > 0)
        mains.append(df.filter(keep).with_columns(pl.Series("u", u[keep].astype(np.int8))))
        sides.append(x.filter(keep))
    side.finish()
    m, s = pl.concat(mains), pl.concat(sides)
    out = os.path.join(a.root, f"dnsample_{c}.parquet")
    m.write_parquet(out + ".tmp")
    s.write_parquet(features_x.side_path(out) + ".tmp")
    os.replace(out + ".tmp", out)
    os.replace(features_x.side_path(out) + ".tmp", features_x.side_path(out))
    rep = {"chrom": c, "frac": a.frac, "rows": m.height, "u_rows": int(m["u"].sum()), "dnm_rows": int((m["dnm"] > 0).sum()),
           "dnm_total": int(m["dnm"].sum()), "all_rows": pf.metadata.num_rows}
    json.dump(rep, open(os.path.join(os.path.abspath(a.root) + "_x", f"dnsample_{c}.json"), "w"))
    print(rep, flush=True)


if __name__ == "__main__":
    main()
