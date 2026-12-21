#!/usr/bin/env python3
"""Adds the small RNA offset (K 0 offsets on all four cells, work/q45/offsets_K0.tsv)
to V1ss as layer-A feature srna (5 levels, level 0 = 0): V1ss_f{t} gets set t (fitted on fold t's de novos), V1ssrel_f{t} set 2
(all de novos). The previous params are kept as V1ss0_f{t} / V1ssrel0_f{t}."""
import json
import os
import shutil

import polars as pl

os.chdir(os.path.dirname(os.path.abspath(__file__)))
offs = pl.read_csv("work/q45/offsets_K0.tsv", separator="\t").sort("set", "cell")
w = {s: [0.0] + offs.filter(pl.col("set") == s)["off"].to_list() for s in (0, 1, 2)}
assert all(offs.filter(pl.col("set") == s)["cell"].to_list() == [1, 2, 3, 4] for s in (0, 1, 2))
for t in (0, 1):
    for name, s in (("V1ss", t), ("V1ssrel", 2)):
        d, old = f"work/fit/{name}_f{t}", f"work/fit/{name}0_f{t}"
        if not os.path.exists(old):
            shutil.copytree(d, old)
        p = json.load(open(f"{old}/params.json"))
        assert p["train"]["val"] == t and "srna" not in p["A"]
        p["A"]["srna"] = w[s]
        p["spec"]["A"]["srna"] = [5, 0.0]
        p["train"]["srna_offsets"] = f"work/q45/offsets_K0.tsv set {s} (4 small RNA cells, K 0; q45 variant (c))"
        json.dump(p, open(f"{d}/params.json", "w"))
        print(name, t, "set", s, [round(x, 4) for x in w[s]])
