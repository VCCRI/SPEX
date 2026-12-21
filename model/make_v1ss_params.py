#!/usr/bin/env python3
"""work/fit/V1ss_f{t} = C11ss_f{t} + V1 fine offsets set t on dbc7 (as V1_f{t} = C11_f{t} + set t), and
work/fit/V1ssrel_f{t} = C11ss_f{t} + release offsets (set 2), for the obs file's phat_rel."""
import json
import os

import numpy as np
import polars as pl

os.chdir(os.path.dirname(os.path.abspath(__file__)))
offs = pl.read_csv("work/v1fine/offsets.tsv", separator="\t")
dbc = {}
for s in (0, 1, 2):
    a = np.zeros(42)
    for r in offs.filter(pl.col("set") == s).iter_rows(named=True):
        a[r["dbin"] * 7 + r["cls7"]] = r["off"]
    dbc[s] = a
for t in (0, 1):
    v1 = json.load(open(f"work/fit/V1_f{t}/params.json"))
    assert np.allclose(v1["A"]["dbc7"], dbc[t]), t
    for name, s in (("V1ss", t), ("V1ssrel", 2)):
        p = json.load(open(f"work/fit/C11ss_f{t}/params.json"))
        assert p["train"] == {"col": "fold", "val": t} and "dbc7" not in p["A"]
        p["A"]["dbc7"] = dbc[s].tolist()
        p["spec"]["A"]["dbc7"] = [42, 0.0]
        p["train"]["v1_offsets"] = f"work/v1fine/offsets.tsv set {s} (dbin 1-5 x cls7, K 20)"
        os.makedirs(f"work/fit/{name}_f{t}", exist_ok=True)
        json.dump(p, open(f"work/fit/{name}_f{t}/params.json", "w"))
        print(name, t, "set", s)
