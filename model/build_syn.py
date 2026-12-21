#!/usr/bin/env python3
"""V6 training rows: the C11 N1 sample plus every possible synonymous SNV, one chromosome.

  build_syn.py CHROM    -> work/feat11s/sample_chrN.parquet (feat11 sample columns + syn, inb) and work/feat11s_x/sample_chrN.parquet
                           (feat11_x sample columns), same rows and order

Synonymous: in the CDS of a GENCODE v49 Ensembl_canonical protein_coding transcript (complete CDS: no cds_start_NF / cds_end_NF,
length a multiple of 3, no N), the alt keeps the amino acid (stop codon excluded, as GENCODE CDS excludes it); dropped if the
same alt is non-synonymous in any complete protein_coding transcript, if the position is in the CDS of an incomplete one, or
within 3 bp of an internal CDS segment end of any protein_coding transcript (splice region). Rows come from
work/feat11 (site filters already applied), excluding N1 rows. Columns: syn (1 synonymous row, 0 N1 sample row); inb (1 for every
N1 row and a 2% random subset of syn rows, the N1 sampling rate; 0 otherwise). V6a fits all rows, V6b fits inb == 1 (--ref inb).
"""
import gzip
import json
import os
import re
import sys

import numpy as np
import polars as pl
import pyarrow.parquet as pq

import features_x
import score_imaps
from build_featr import GTF
from build_sites import read_chrom

os.chdir(os.path.dirname(os.path.abspath(__file__)))
chrom = int(sys.argv[1])
c = f"chr{chrom}"
AA64 = np.array([{a + b + d: "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"[16 * i + 4 * j + k]
                   for i, a in enumerate("TCAG") for j, b in enumerate("TCAG") for k, d in enumerate("TCAG")}[x + y + z]
                  for x in "ACGT" for y in "ACGT" for z in "ACGT"])   # index 16 * b1 + 4 * b2 + b3, bases A0 C1 G2 T3
COMP = np.array([3, 2, 1, 0, 4])

tx = {}
with gzip.open(GTF, "rt") as fh:
    for line in fh:
        if not line.startswith(c + "\t"):
            continue
        f = line.split("\t")
        if f[2] not in ("transcript", "CDS") or 'transcript_type "protein_coding"' not in f[8]:
            continue
        t = re.search(r'transcript_id "([^"]+)', f[8]).group(1)
        r = tx.setdefault(t, {"strand": f[6], "CDS": [], "canon": False, "nf": False})
        if f[2] == "transcript":
            r["canon"] = "Ensembl_canonical" in f[8]
            r["nf"] = "cds_start_NF" in f[8] or "cds_end_NF" in f[8]
        else:
            r["CDS"].append((int(f[3]), int(f[4])))
seq = read_chrom(c)
syn, non, near, veto = [], [], [], []
nt = 0
for r in tx.values():
    if not r["CDS"]:
        continue
    segs = sorted(r["CDS"], reverse=r["strand"] == "-")
    pos = np.concatenate([np.arange(a, b + 1) if r["strand"] == "+" else np.arange(b, a - 1, -1) for a, b in segs])
    lo, hi = min(a for a, _ in segs), max(e for _, e in segs)
    for a, e in segs:   # splice region: 3 bp inside each CDS segment end that is not the outer end of the CDS
        if a != lo:
            near.append(np.arange(a, a + 3))
        if e != hi:
            near.append(np.arange(e - 2, e + 1))
    g = seq[pos - 1].astype(np.int64)
    if r["nf"] or len(pos) % 3 or (g > 3).any():
        veto.append(pos)   # frame unknown: no position of this CDS can be called synonymous
        continue
    b = g if r["strand"] == "+" else COMP[g]
    cod = b.reshape(-1, 3)
    ci = np.repeat(cod[:, 0] * 16 + cod[:, 1] * 4 + cod[:, 2], 3)
    w = np.tile([16, 4, 1], len(cod))
    for alt in range(4):
        k = b != alt
        new = ci[k] + (alt - b[k]) * w[k]
        same = (AA64[new] == AA64[ci[k]]) & (AA64[ci[k]] != "*")
        key = pos[k] * 4 + (alt if r["strand"] == "+" else COMP[alt])
        non.append(key[~same])
        if r["canon"]:
            syn.append(key[same])
    nt += r["canon"]
syn, non = np.unique(np.concatenate(syn)), np.unique(np.concatenate(non))
cat = lambda x: np.unique(np.concatenate(x)) if x else np.zeros(0, np.int64)
near, veto = cat(near), cat(veto)
keep = syn[~np.isin(syn, non) & ~np.isin(syn // 4, near) & ~np.isin(syn // 4, veto)]
print(c, nt, "canonical transcripts,", len(syn), "syn keys,", len(keep), "after veto by all protein_coding CDS / splice region",
      flush=True)

fp = f"work/feat11/{c}.parquet"
pf = pq.ParquetFile(fp)
smp_main = pl.read_parquet(f"work/feat11/sample_{c}.parquet")
smp_side = pl.read_parquet(f"work/feat11_x/sample_{c}.parquet")
xcols = [k for k in smp_side.columns if k not in ("pos", "sub6")]
side = features_x.AlignedSide(features_x.side_path(fp), xcols, 5_000_000)
mains, sides = [], []
for batch in pf.iter_batches(batch_size=5_000_000, columns=smp_main.columns):
    df = pl.from_arrow(batch)
    sx = side.take(batch.num_rows)
    _, alt = score_imaps.unfold(df, seq)
    k = np.isin(df["pos"].to_numpy().astype(np.int64) * 4 + alt, keep) & (df["n1"].to_numpy() != 1)
    if k.any():
        m = pl.Series(k)
        mains.append(df.filter(m))
        sides.append(sx.filter(m))
side.finish()
sm, ss = pl.concat(mains), pl.concat(sides)
assert (sm["pos"] == ss["pos"]).all() and (sm["sub6"] == ss["sub6"].cast(sm["sub6"].dtype)).all()
obs = sm["outcome"].to_numpy() > 0
csq = sm["csq"].to_numpy()[obs]
print("observed syn rows", len(csq), "gnomAD csq share", {k: round(float((csq == k).mean()), 4) for k in (-1, 0, 1, 2, 3)}, flush=True)
assert (csq == 1).mean() > 0.8, "observed synonymous rows mostly not gnomAD synonymous: key or strand error"
rng = np.random.default_rng(1000 + chrom)
inb = (rng.random(sm.height) < 0.02).astype(np.int8)
main = pl.concat([smp_main.with_columns(pl.lit(0, pl.Int8).alias("syn"), pl.lit(1, pl.Int8).alias("inb")),
                  sm.with_columns(pl.lit(1, pl.Int8).alias("syn"), pl.Series("inb", inb))])
sidef = pl.concat([smp_side, ss.select(smp_side.columns).cast(smp_side.schema)])
os.makedirs("work/feat11s", exist_ok=True)
os.makedirs("work/feat11s_x", exist_ok=True)
for d, x in (("work/feat11s", main), ("work/feat11s_x", sidef)):
    x.write_parquet(f"{d}/sample_{c}.parquet.tmp")
for d in ("work/feat11s", "work/feat11s_x"):
    os.replace(f"{d}/sample_{c}.parquet.tmp", f"{d}/sample_{c}.parquet")
rep = {"transcripts": nt, "syn_keys": int(len(keep)), "syn_rows": sm.height, "syn_inb": int(inb.sum()), "n1_rows": smp_main.height,
       "syn_observed": int(obs.sum()), "observed_csq": {str(k): int((csq == k).sum()) for k in (-1, 0, 1, 2, 3)},
       "by_fold": sm["fold"].value_counts().rows()}
json.dump(rep, open(f"work/feat11s_x/sample_{c}.json", "w"))
print(json.dumps(rep), flush=True)

