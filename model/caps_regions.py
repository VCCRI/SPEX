#!/usr/bin/env python3
"""CAPS for intronic / intergenic split by N1, and UTRs, for C10noB, C8 and phat_v2 from the sums cache of caps_tables.py (caps_tables.py q30)."""
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "q30"
sys.argv = ["caps_tables.py", TAG]
src = open("caps_tables.py").read().split("cls = pl.col(\"cls\")")[0]
exec(src)
cls = pl.col("cls")
G = {"intronic (all)": cls == 5, "intronic non-N1": (cls == 5) & (pl.col("n1") == 0), "intronic N1": (cls == 5) & (pl.col("n1") == 1),
     "intergenic non-N1": (cls == 0) & (pl.col("n1") == 0), "intergenic N1": (cls == 0) & (pl.col("n1") == 1),
     "N1 control": pl.col("n1") == 1, "5' UTR": (pl.col("reg") & 1) > 0, "3' UTR": (pl.col("reg") & 2) > 0}
rows = []
for g, f in G.items():
    for m in (("c10nob", "c8", "ie") if TAG == "q30" else M):
        n, b, u = infl(d.filter(f), m)
        rows.append({"group": g, "model": NAME[m], "n": n, "caps": b, "se": se(u["u"].to_numpy())})
t = pl.DataFrame(rows)
t.write_csv("notes/caps_regions_C10noB.tsv" if TAG == "q30" else f"notes/caps_regions_{TAG}.tsv", separator="\t")
with pl.Config(tbl_rows=40, float_precision=5):
    print(t)
