#!/usr/bin/env python3
"""V1ss per-observed-SNV file, one chromosome: work/v1ss/obs_chrN.parquet (pos, alt_g, phat_ho, phat_rel) in export_q31
order (as work/v1fine/obs_chrN), from work/export_v1ss (phat_v1ss, per-fold offsets) and work/export_v1ssrel (release offsets).
  spex_obs.py CHROM"""
import os
import sys

import polars as pl

os.chdir(os.path.dirname(os.path.abspath(__file__)))
c = f"chr{int(sys.argv[1])}"
a = pl.read_parquet(f"work/export_v1ss/{c}.parquet", columns=["pos", "alt_g", "phat_v1ss"])
b = pl.read_parquet(f"work/export_v1ssrel/{c}.parquet", columns=["pos", "alt_g", "phat_v1ssrel"])
v = pl.read_parquet(f"work/v1fine/obs_{c}.parquet", columns=["pos", "alt_g", "phat_ho"])
for f in (b, v):
    assert f.height == a.height and (f["pos"] == a["pos"]).all() and (f["alt_g"] == a["alt_g"]).all(), c
os.makedirs("work/v1ss", exist_ok=True)
o = a.rename({"phat_v1ss": "phat_ho"}).with_columns(b["phat_v1ssrel"].alias("phat_rel"))
o.write_parquet(f"work/v1ss/obs_{c}.parquet")
d = (o["phat_ho"] - v["phat_ho"]).abs()
print(c, o.height, "observed; |V1ss - V1| phat_ho max", float(d.max()), "mean", float(d.mean()), "changed > 1e-6", int((d > 1e-6).sum()), flush=True)
