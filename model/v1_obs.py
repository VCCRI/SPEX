#!/usr/bin/env python3
"""V1 fine per-observed-SNV file, one chromosome: work/v1fine/obs_chrN.parquet (pos, alt_g, phat_ho, phat_rel), rows in
export_q31 order, from work/v1fine/chrN.parquet (dnm_offsets.py). Checks phat_ho against export_q32 phat_c11dn_fine (V1 fine as
first computed) and against work/export_v1 phat_v1 (V1 params work/fit/V1_f*, the paper-pack route).
  v1_obs.py CHROM"""
import os
import sys

import polars as pl

os.chdir(os.path.dirname(os.path.abspath(__file__)))
c = f"chr{int(sys.argv[1])}"
o = (pl.scan_parquet(f"work/v1fine/{c}.parquet").select("pos", "alt_g", "outcome", "phat_ho", "phat_rel")
     .filter(pl.col("outcome") > 0).drop("outcome").collect(engine="streaming"))
q = pl.read_parquet(f"work/export_q31/{c}.parquet", columns=["pos", "alt_g"])
x = pl.read_parquet(f"work/export_q32/{c}.parquet", columns=["pos", "alt_g", "phat_c11dn_fine"])
v = pl.read_parquet(f"work/export_v1/{c}.parquet", columns=["pos", "alt_g", "phat_v1"])
for f in (q, x, v):
    assert f.height == o.height and (f["pos"] == o["pos"]).all() and (f["alt_g"] == o["alt_g"]).all(), c
d1 = float((o["phat_ho"] - x["phat_c11dn_fine"]).abs().max())
d2 = float((o["phat_ho"] - v["phat_v1"]).abs().max())
assert d1 < 1e-5 and d2 < 1e-5, (d1, d2)
o.write_parquet(f"work/v1fine/obs_{c}.parquet")
print(c, o.height, "observed; max |phat_ho - export_q32 fine|", d1, "; |phat_ho - export_v1|", d2, flush=True)
