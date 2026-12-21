#!/usr/bin/env python3
"""C11 feature roots for one chromosome.

  build_feat11.py CHROM

work/feat11/{,sample_}chrN.parquet   symlinks to the files behind work/featr (nothing copied)
work/feat11_x/{,sample_}chrN.parquet work/featr_x columns plus gs7 = gstate * 7 + cls7 (0..27); cls7 = sub6, except CpG C>T
                                     (tcls 0) = 6. gstate comes from GENCODE v49 genes (features_x.py); sub6 / tcls from sequence.
work/feat11w/sample_chrN.parquet     weighted training rows, all columns merged (main + side + gs7 + w): the 2% N1 sample without
                                     CpG-island rows (w 1) plus every N1 row inside a CpG island from the full table (w 0.02).
"""
import json
import os
import sys

import numpy as np
import polars as pl

D = os.path.dirname(os.path.abspath(__file__))
c = f"chr{int(sys.argv[1])}"
W = f"{D}/work"
for d in ("feat11", "feat11_x", "feat11w"):
    os.makedirs(f"{W}/{d}", exist_ok=True)
gs7 = (pl.col("gstate").cast(pl.Int16) * 7 + pl.when(pl.col("tcls") == 0).then(6).otherwise(pl.col("sub6"))).cast(pl.Int8).alias("gs7")
rep = {"chrom": c}
merged = {}
for kind in ("", "sample_"):
    src = os.path.realpath(f"{W}/featr/{kind}{c}.parquet")
    link = f"{W}/feat11/{kind}{c}.parquet"
    if not os.path.lexists(link):
        os.symlink(src, link)
    elif os.path.realpath(link) != src:
        raise SystemExit(f"{link} does not point to {src}")
    main = pl.scan_parquet(src).select("pos", "sub6", "tcls")
    side = pl.scan_parquet(f"{W}/featr_x/{kind}{c}.parquet")
    m, s = main.collect(), side.collect()
    if m.height != s.height or not (m["pos"] == s["pos"]).all() or not (m["sub6"] == s["sub6"]).all():
        raise SystemExit(f"{kind}{c}: featr and featr_x rows differ")
    out = s.with_columns(m["tcls"]).with_columns(gs7).drop("tcls")
    assert out["gs7"].min() >= 0 and out["gs7"].max() <= 27 and out["gs7"].null_count() == 0
    out.write_parquet(f"{W}/feat11_x/{kind}{c}.parquet.tmp", compression="zstd", row_group_size=2_000_000)
    os.replace(f"{W}/feat11_x/{kind}{c}.parquet.tmp", f"{W}/feat11_x/{kind}{c}.parquet")
    rep[f"{kind}rows"] = out.height
    rep[f"{kind}gs7"] = np.bincount(out["gs7"].to_numpy(), minlength=28).tolist()
    del m, s, out
smp = pl.read_parquet(f"{W}/featr/sample_{c}.parquet").hstack(
    pl.read_parquet(f"{W}/feat11_x/sample_{c}.parquet").drop("pos", "sub6"))
assert (smp["n1"] == 1).all()
isl = pl.col("cgi6") >= 12
full = pl.scan_parquet(f"{W}/featr/{c}.parquet").with_row_index("ix").filter((pl.col("n1") == 1) & isl).collect()
sx = pl.scan_parquet(f"{W}/feat11_x/{c}.parquet").with_row_index("ix").filter(pl.col("ix").is_in(full["ix"].implode())).collect()
assert sx.height == full.height and (sx["pos"] == full["pos"]).all() and (sx["sub6"] == full["sub6"]).all()
full = full.drop("ix").hstack(sx.drop("ix", "pos", "sub6"))
rows = pl.concat([smp.filter(~isl).with_columns(pl.lit(1.0).alias("w")),
                  full.select(smp.columns).with_columns(pl.lit(0.02).alias("w"))])
rows.write_parquet(f"{W}/feat11w/sample_{c}.parquet.tmp")
os.replace(f"{W}/feat11w/sample_{c}.parquet.tmp", f"{W}/feat11w/sample_{c}.parquet")
rep |= {"w_sample_rows_kept": int(smp.filter(~isl).height), "w_sample_island_rows_dropped": int(smp.filter(isl).height),
        "w_island_rows_added": full.height, "w_island_observed": int((full["outcome"] > 0).sum())}
json.dump(rep, open(f"{W}/feat11w/{c}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if "gs7" not in k}))
