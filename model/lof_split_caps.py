#!/usr/bin/env python3
"""CAPS of the 'lof' class (cls 3) split by worst_csq (canonical-transcript VEP 105, gnomAD v4.1 base table), for C10noB, C8 and
phat_v2, held out (work/export_q30). SE: ratio-mean cluster SE over 1-Mb blocks. Writes notes/lof_split_caps.tsv."""
import sys

import numpy as np
import polars as pl

from build_sites import BASE

CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
M = {"C10noB": "phat_c10nob", "C8": "phat_c8", "phat_v2": "phat_ie"}
EXTRA = {"q31": ("work/export_q31", {"C11": "phat_c11"}),
         "v5": ("work/export_v5", {"V5": "phat_v5"}), "v1": ("work/export_v1", {"V1": "phat_v1"}), "v1ss": ("work/export_v1ss", {"V1ss": "phat_v1ss"}), "v6": ("work/export_v6", {"V6a": "phat_c11syna", "V6b": "phat_c11synb"})}.get(sys.argv[1] if len(sys.argv) > 1 else "", None)
SUF = f"_{sys.argv[1]}" if EXTRA else ""
M |= EXTRA[1] if EXTRA else {}
GROUPS = {"canonical LoF (stop_gained, splice donor/acceptor)": ["stop_gained", "splice_donor_variant", "splice_acceptor_variant"],
          "stop_gained": ["stop_gained"], "splice donor/acceptor": ["splice_donor_variant", "splice_acceptor_variant"],
          "splice_region_variant": ["splice_region_variant"],
          "other (start/stop lost, stop retained, ...)": ["start_lost", "stop_lost", "stop_retained_variant",
                                                          "incomplete_terminal_codon_variant", "coding_sequence_variant"]}
parts = []
for c in range(1, 23):
    e = pl.read_parquet(f"work/export_q30/chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "cls", "single", "block",
                        *[v for k, v in M.items() if not EXTRA or k not in EXTRA[1]]])
    if EXTRA:   # same rows as export_q30; checked by pos
        x = pl.read_parquet(f"{EXTRA[0]}/chr{c}.parquet", columns=["pos", *EXTRA[1].values()])
        assert x.height == e.height and (x["pos"] == e["pos"]).all(), c
        e = e.hstack(x.drop("pos"))
    e = e.filter(pl.col("cls") == 3)
    b = (pl.scan_parquet(BASE).select("locus", "alleles", "AC", "filters", "worst_csq")
         .filter(pl.col("locus").str.starts_with(f"chr{c}:") & (pl.col("AC") > 0) & (pl.col("filters") == "PASS"))
         .with_columns(pl.col("locus").str.split(":").list.get(1).cast(pl.Int32).alias("pos"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 1).replace_strict(CODE, default=None).cast(pl.Int8).alias("ref_g"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 2).replace_strict(CODE, default=None).cast(pl.Int8).alias("alt_g"))
         .drop_nulls(["ref_g", "alt_g"]).select("pos", "ref_g", "alt_g", "worst_csq").collect(engine="streaming"))
    j = e.join(b, on=["pos", "ref_g", "alt_g"], how="left")
    assert j.height == e.height, c
    print("chr", c, e.height, "unmatched", j["worst_csq"].null_count(), flush=True)
    parts.append(j.with_columns(pl.lit(c).alias("chrom")))
d = pl.concat(parts)
print(d.group_by("worst_csq").len().sort("len", descending=True))
rows = []
for g, cs in GROUPS.items():
    s = d.filter(pl.col("worst_csq").is_in(cs))
    for m, col in M.items():
        k = s.group_by("chrom", "block").agg(pl.len().alias("n"), pl.col("single").cast(pl.Int64).sum().alias("O"),
                                             pl.col(col).cast(pl.Float64).sum().alias("E"))
        n = k["n"].sum()
        dd = (k["O"] - k["E"]).to_numpy()
        bb = dd.sum() / n
        u = (dd - k["n"].to_numpy() * bb) / n
        rows.append({"group": g, "model": m, "n": n, "caps": bb, "se": float(np.sqrt(len(u) / (len(u) - 1) * (u ** 2).sum()))})
t = pl.DataFrame(rows)
t.write_csv(f"notes/lof_split_caps{SUF}.tsv", separator="\t")
with pl.Config(tbl_rows=40, float_precision=5, fmt_str_lengths=60):
    print(t)
