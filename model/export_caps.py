#!/usr/bin/env python3
"""Per-SNV held-out phat of the listed models for every observed SNV of one chromosome, joined to imaps_exact's phat_v2
(released all-autosome fit, as used in the paper, and the parity refit, held out), plus CAPS sums by variant class.

  export_caps.py CHROM [MODELS OUTDIR [FEAT]]    (MODELS: comma-separated fitted models, e.g. C8,C10B; OUTDIR: export directory; defaults in the code)

Classes as inherited_bias.py: 1 syn (csq 1), 2 mis (csq 2), 3 lof (csq 3), 4 ncex (csq 0 in an exon), 5 intr (csq 0 in a
gene, not in an exon), 0 other (csq 0 outside genes). n1 is a separate flag (N1 overlaps intr). ie = 0 no row (or a ref
mismatch) in either phat_v2 fit, released or parity refit; 1 matched in both and fails imaps_exact's fit filters, 2 matched and passes.
Outputs: work/export/chr{N}.parquet (per SNV), work/export/caps_chr{N}.parquet (n, O = singletons, E_<model> per
cls x n1 x ie x block; E columns are null-safe because unmatched rows have E_ie = 0 and are kept apart by ie = 0).
"""
import json
import os
import sys

import numpy as np
import polars as pl
import pyarrow.parquet as pq

import apply_eval
import features_x
import score_imaps
from build_sites import read_chrom

D = os.path.dirname(os.path.abspath(__file__))
chrom = int(sys.argv[1])
c = f"chr{chrom}"
held = chrom % 2
SLICE = 5_000_000
MODELS = sys.argv[2].split(",")
OUT = sys.argv[3] if len(sys.argv) > 3 else f"{D}/work/export"
FEAT = sys.argv[4] if len(sys.argv) > 4 else f"{D}/work/featq"   # e.g. work/featr (same rows, side table adds exd6, cgacc, reg10)
pars = {m: json.load(open(f"{D}/work/fit/{m}_f{1 - held}/params.json")) for m in MODELS}
for m, par in pars.items():
    assert (par["train"]["col"], par["train"]["val"]) == ("fold", 1 - held) and par["train"].get("ref", "n1") in ("n1", "inb"), (m, par["train"])   # models trained on N1 + 2% synonymous (ref inb) are accepted
ho_dir = f"{D}/work/imaps_fold/train_{'even' if held else 'odd'}/apply"
assert chrom not in score_imaps.fit_chroms(ho_dir)[0]

ie_rel = score_imaps.load_imaps(score_imaps.IE_FINAL, chrom).select("key", "ref_c", "phat_v2", "ie_pass")
ie_ho = score_imaps.load_imaps(ho_dir, chrom).select("key", pl.col("ref_c").alias("ref_ho"), pl.col("phat_v2").alias("phat_ie_ho"))
seq = read_chrom(c)

need = sorted({f for par in pars.values() for f in list(par["A"]) + list(par["B"]) + [par["spec"]["theta_class"]]})
fp = f"{FEAT}/{c}.parquet"
pf = pq.ParquetFile(fp)
xcols = sorted(set(need) - set(pf.schema_arrow.names))
cols = sorted((set(need) - set(xcols)) | {"pos", "sub6", "ctx7", "outcome", "csq", "n1", "fold", "block"})
side = features_x.AlignedSide(features_x.side_path(fp), xcols, SLICE)
sites = pl.read_parquet(f"{D}/work/sites/{c}.parquet", columns=["pos", "csq", "flags"])
assert sites.height == pf.metadata.num_rows

parts, aggs = [], []
cnt = {"obs": 0, "matched": 0, "ref_mismatch": 0, "matched_ho": 0}
off = 0
for batch in pf.iter_batches(batch_size=SLICE, columns=cols):
    df = features_x.attach(pl.from_arrow(batch), side.take(batch.num_rows), xcols)
    s = sites.slice(off, df.height)
    off += df.height
    assert (s["pos"] == df["pos"]).all() and (s["csq"] == df["csq"]).all()
    df = df.with_columns(s["flags"]).filter((pl.col("outcome") > 0) & (pl.col("fold") == held))
    if df.height == 0:
        continue
    cnt["obs"] += df.height
    fl = df["flags"].to_numpy().astype(np.int64)
    gene, exon = ((fl >> 11) & 1) == 1, ((fl >> 12) & 1) == 1
    csq = df["csq"].to_numpy()
    cls = np.select([csq == 1, csq == 2, csq == 3, (csq == 0) & exon, (csq == 0) & gene], [1, 2, 3, 4, 5], 0)
    rc, ac = score_imaps.unfold(df, seq)
    df = df.with_columns(pl.Series("key", df["pos"].to_numpy().astype(np.int64) * 4 + ac), pl.Series("ref_g", rc.astype(np.int8)),
                         pl.Series("alt_g", ac.astype(np.int8)), pl.Series("cls", cls.astype(np.int8)),
                         *[pl.Series(f"phat_{m.lower()}", apply_eval.predict(df, par)["phat"].astype(np.float32)) for m, par in pars.items()])
    df = df.join(ie_rel, on="key", how="left", maintain_order="left").join(ie_ho, on="key", how="left", maintain_order="left")
    bad = df["phat_v2"].is_not_null() & (df["ref_c"] != df["ref_g"])
    cnt["ref_mismatch"] += int(bad.sum()) + int((df["phat_ie_ho"].is_not_null() & (df["ref_ho"] != df["ref_g"])).sum())
    ok = df["phat_v2"].is_not_null() & ~bad & df["phat_ie_ho"].is_not_null() & (df["ref_ho"] == df["ref_g"])
    cnt["matched"] += int(ok.sum())
    cnt["matched_ho"] += int(df["phat_ie_ho"].is_not_null().sum())
    df = df.with_columns(pl.when(pl.Series(ok)).then(1 + pl.col("ie_pass")).otherwise(0).cast(pl.Int8).alias("ie"),
                         pl.when(pl.Series(ok)).then(pl.col("phat_v2")).otherwise(None).cast(pl.Float32).alias("phat_ie"),
                         pl.when(pl.Series(ok)).then(pl.col("phat_ie_ho")).otherwise(None).cast(pl.Float32).alias("phat_ie_ho"),
                         (pl.col("outcome") == 1).cast(pl.Int8).alias("single"), pl.col("n1").cast(pl.Int8))
    out = df.select(pl.col("pos").cast(pl.Int32), "ref_g", "alt_g", "cls", "n1", "ie", "single", "block",
                    *[f"phat_{m.lower()}" for m in MODELS], "phat_ie", "phat_ie_ho")
    parts.append(out)
    aggs.append(out.group_by("cls", "n1", "ie", "block").agg(
        pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
        *[pl.col(f"phat_{m}").cast(pl.Float64).fill_nan(None).fill_null(0).sum().alias(f"E_{m}") for m in [x.lower() for x in MODELS] + ["ie", "ie_ho"]]))
side.finish()
assert off == sites.height

os.makedirs(OUT, exist_ok=True)
pl.concat(parts).write_parquet(f"{OUT}/{c}.parquet", compression="zstd")
agg = pl.concat(aggs).group_by("cls", "n1", "ie", "block").agg(pl.all().sum())
agg.write_parquet(f"{OUT}/caps_{c}.parquet")
print(c, json.dumps(cnt), "match", round(cnt["matched"] / cnt["obs"], 4))
if cnt["ref_mismatch"]:
    raise SystemExit(f"{c}: {cnt['ref_mismatch']} ref mismatches against phat_v2")
