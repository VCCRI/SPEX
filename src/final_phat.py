"""Shared access to the per-SNV CAPS calibration (autosomes only by default). PHAT_VERSION selects the table: v2 (default) reads
run/phat_v2/rec/apply_avg; v1 reads run/final/phat_final_chr*.parquet (chrom, pos, ref_g, alt_g, phat_v1, phat_v1gc, ...), all 557.3 M SNVs
of benchmark/work/gnomad41_shap_gw.parquet (chrX/Y with autosomal cells, flagged xy). For v1 the column used is fixed by the held-out GC rule
(run/final/heldout/gc_decision.txt: adopt_gc True -> phat_v1gc, else phat_v1); override with env PHAT_V1_COL.
  import sys; sys.path.insert(0, '/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact'); import final_phat
  final_phat.register(con)          # duckdb view phat_snv(chrom, pos, ref_g, alt_g, phat)
  ... JOIN phat_snv p USING (chrom, pos, ref_g, alt_g)"""
import os
D = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/run/final"
def column():
    if os.environ.get("PHAT_V1_COL"): return os.environ["PHAT_V1_COL"]
    f = f"{D}/heldout/gc_decision.txt"
    if not os.path.exists(f): raise SystemExit(f"final_phat: {f} missing (held-out GC decision not made); set PHAT_V1_COL")
    return "phat_v1gc" if open(f).readline().strip().split("\t")[1] == "True" else "phat_v1"
# chrX/Y excluded by default: the methylation BED has no X/Y rows, so CpG transitions there fall back to our
# methylation_level, which is mis-binned (context-table methyl_mean is a percent, binned with fraction cut-offs). Inner joins
# therefore drop X/Y SNVs. Set PHAT_V1_XY=1 to include them.
XY = os.environ.get("PHAT_V1_XY") == "1"
WHERE = "" if XY else " WHERE chrom NOT IN ('X', 'Y')"
# Exon term, scale B: env PHAT_V1X_LEVEL = E1 | E2 | E3 | E4 gives phat_v1x = phat_v1 + delta(cell) for SNVs in
# any GENCODE v49 CDS (ie_exonterm.py: per-SNV cds flag and cell key in run/xterm/xkey_chr*.parquet, deltas in run/xterm/est/delta_<level>.tsv).
# Unset (default) = scale A, phat_v1 unchanged. Deltas were estimated on the GC-corrected column, so the switch requires phat_v1gc; autosomes only.
XD = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/run/xterm"
def xlevel():
    L = os.environ.get("PHAT_V1X_LEVEL", "")
    if not L: return ""
    if L not in ("E1", "E2", "E3", "E4"): raise SystemExit(f"final_phat: PHAT_V1X_LEVEL={L!r}, expected E1..E4 or unset")
    if column() != "phat_v1gc": raise SystemExit(f"final_phat: exon-term deltas are on phat_v1gc, column is {column()}")
    if XY: raise SystemExit("final_phat: PHAT_V1X_LEVEL is autosomes only; unset PHAT_V1_XY")
    import glob as _g
    nx = len(_g.glob(f"{XD}/xkey_chr*.parquet")); dt = open(f"{XD}/est/delta_{L}.tsv").read().split("\n")[1:]
    ks = {int(l.split("\t")[0]) for l in dt if l.strip()}
    if nx != 22 or ks != set(range(96)): raise SystemExit(f"final_phat: exon-term inputs incomplete ({nx} xkey files, {len(ks)} delta keys); inner joins would drop SNVs")
    return L
def _xjoin(alias):
    """(extra SQL added to the phat value, FROM-clause joins) for the exon term on table alias"""
    L = xlevel()
    if not L: return "", ""
    return (" + CASE WHEN xk.cds THEN xd.delta ELSE 0 END",
            f" JOIN read_parquet('{XD}/xkey_chr*.parquet') xk ON xk.chrom = {alias}.chrom AND xk.pos = {alias}.pos AND xk.ref_g = {alias}.ref_g"
            f" AND xk.alt_g = {alias}.alt_g JOIN read_csv('{XD}/est/delta_{L}.tsv', delim='\t', header=true) xd ON xd.xkey = xk.xkey")
# PHAT_VERSION unset or v2 -> register / pandas_merge read
# run/phat_v2/rec/apply_avg/phat_v2_chr*.parquet (column phat_v2 incl. GC and access offset; autosomes only; no exon term).
# PHAT_VERSION=v1 reads the v1 table (needed for PHAT_V1_XY / PHAT_V1X_LEVEL / PHAT_V1_COL); v2c is an alternative v2 table.
# register_models under v2 gives phat_v2 in place of phat_v1 beside the baselines (CAPS 2024, MAPS, iMAPS).
# The phat_ctl* negative-control columns in that table come from ie_controls.py and do not depend on the model.
V2DIRS = {"v2c": "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/run/phat_v2c/apply_v8",
          "v2": "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/run/phat_v2/rec/apply_avg"}
def version():
    v = os.environ.get("PHAT_VERSION") or "v2"
    if v not in ("v1", "v2c", "v2"): raise SystemExit(f"final_phat: PHAT_VERSION={v!r}, expected v1, v2 or v2c")
    if v != "v1" and (XY or os.environ.get("PHAT_V1X_LEVEL")): raise SystemExit(f"final_phat: PHAT_VERSION {v} (default since 2026-12-03) is autosomes only and has no exon term; "
                                                                               "set PHAT_VERSION=v1 to use PHAT_V1_XY / PHAT_V1X_LEVEL")
    if v != "v1" and os.environ.get("PHAT_V1_COL"): raise SystemExit(f"final_phat: PHAT_V1_COL applies to v1 only; set PHAT_VERSION=v1")
    return v
def label():
    if version() != "v1": return "phat_" + version()
    c = column(); L = xlevel(); return f"{c}+x{L}" if L else c
def register(con, name="phat_snv"):
    if version() != "v1":
        import glob as _g; V2D = V2DIRS[version()]
        assert len(_g.glob(f"{V2D}/phat_v2_chr*.parquet")) == 22, f"final_phat: {label()} needs 22 autosome files"
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT chrom, pos, ref_g, alt_g, CAST(phat_v2 AS DOUBLE) AS phat "
                    f"FROM read_parquet('{V2D}/phat_v2_chr*.parquet')")
        print(f"final_phat: {name} <- {label()} from {V2D} (autosomes only)", flush=True)
        return label()
    c = column(); add, jn = _xjoin("f")
    w = "" if XY else " WHERE f.chrom NOT IN ('X', 'Y')"
    con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT f.chrom, f.pos, f.ref_g, f.alt_g, CAST(f.{c} AS DOUBLE){add} AS phat "
                f"FROM read_parquet('{D}/phat_final_chr*.parquet') f{jn}{w}")
    print(f"final_phat: {name} <- {label()} from {D}{'' if XY else ' (autosomes only)'}", flush=True)
    return label()
def pandas_merge(df, on=("chrom", "pos", "ref_g", "alt_g")):
    """Replace/attach column 'phat' from the selected version (default phat_v2); chrX/Y rows dropped unless PHAT_V1_XY=1 (so callers must compare to the autosomal count)."""
    import duckdb
    if not XY:
        xy = df["chrom"].astype(str).isin(["X", "Y", "chrX", "chrY"]); print(f"final_phat: dropped {int(xy.sum()):,} chrX/Y rows", flush=True)
        df = df[~xy].reset_index(drop=True)
    con = duckdb.connect(); register(con); con.register("df_in", df[list(on)].drop_duplicates())
    p = con.execute(f"SELECT d.*, p.phat FROM df_in d JOIN phat_snv p USING ({', '.join(on)})").df()
    out = df.drop(columns=["phat"], errors="ignore").merge(p, on=list(on), how="left")
    miss = out.phat.isna().sum(); assert miss == 0, f"final_phat: {miss} rows without {label()}"
    return out
# Baseline models (ie_baselines.py): per-SNV CAPS 2024 / MAPS / iMAPS phats on the same key, autosomes only.
DB = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/run/baselines"
MODELS = ["phat_v1", "phat_caps24", "phat_maps", "phat_imaps"]
def register_models(con, name="phat_models"):
    """duckdb view name(chrom, pos, ref_g, alt_g, phat_v1, phat_caps24, phat_maps, phat_imaps, elig_imaps); phat_v1 = the column column()
    picks. elig_imaps = Findlay's variant filters (the exact iMAPS arm keeps only these). Autosomes only (baselines are not fitted for X/Y)."""
    if version() != "v1":                                 # SPEX beside the baselines: phat_v1 column replaced by phat_v2
        import glob as _g; V2D = V2DIRS[version()]; mat = f"{DB}/phat_models_{column()}.parquet"
        assert os.path.exists(mat), f"final_phat: {mat} missing (run materialise_models with PHAT_VERSION=v1)"
        assert len(_g.glob(f"{V2D}/phat_v2_chr*.parquet")) == 22, f"final_phat: {label()} needs 22 autosome files"
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT m.* EXCLUDE (phat_v1), CAST(v.phat_v2 AS DOUBLE) AS phat_v2 "
                    f"FROM read_parquet('{mat}') m JOIN read_parquet('{V2D}/phat_v2_chr*.parquet') v USING (chrom, pos, ref_g, alt_g)")
        print(f"final_phat: {name} <- {mat} with phat_v2 = {label()} from {V2D} (autosomes only)", flush=True)
        return ["phat_v2"] + MODELS[1:]
    c = column(); mat = f"{DB}/phat_models_{c}.parquet"     # materialised once (materialise_models) so aggregates join one table, not two
    if os.path.exists(mat) and not os.environ.get("PHAT_MODELS_VIEW"):
        add, jn = _xjoin("m")
        sel = f"SELECT m.* REPLACE (m.phat_v1{add} AS phat_v1) FROM read_parquet('{mat}') m{jn}" if add else f"SELECT * FROM read_parquet('{mat}')"
        con.execute(f"CREATE OR REPLACE VIEW {name} AS {sel}")
        print(f"final_phat: {name} <- {mat} (phat_v1 = {label()})", flush=True); return MODELS
    if xlevel(): raise SystemExit("final_phat: PHAT_V1X_LEVEL needs the materialised phat_models table")
    con.execute(f"""CREATE OR REPLACE VIEW {name} AS SELECT f.chrom, f.pos, f.ref_g, f.alt_g, CAST(f.{c} AS DOUBLE) AS phat_v1,
        CAST(b.phat_caps24 AS DOUBLE) AS phat_caps24, CAST(b.phat_maps AS DOUBLE) AS phat_maps, CAST(b.phat_imaps AS DOUBLE) AS phat_imaps,
        b.elig_imaps FROM read_parquet('{D}/phat_final_chr*.parquet') f
        JOIN read_parquet('{DB}/phat_base_chr*.parquet') b USING (chrom, pos, ref_g, alt_g) WHERE f.chrom NOT IN ('X', 'Y')""")
    print(f"final_phat: {name} <- phat_v1 ({c}) + caps24 / maps / imaps from {DB} (autosomes only)", flush=True)
    return MODELS
def materialise_models(con):
    """write DB/phat_models_<col>.parquet from the two per-chromosome sets (run once after ie_baselines.py apply)"""
    if xlevel(): raise SystemExit("final_phat: unset PHAT_V1X_LEVEL to materialise (the table stores scale A)")
    if version() != "v1": raise SystemExit("final_phat: materialise_models writes the v1 table; set PHAT_VERSION=v1")
    c = column(); os.environ["PHAT_MODELS_VIEW"] = "1"; register_models(con, "phat_models_src"); del os.environ["PHAT_MODELS_VIEW"]
    mat = f"{DB}/phat_models_{c}.parquet"; ctl = f"{DB}/controls/phat_ctl_chr*.parquet"   # negative controls (ie_controls.py), if built
    import glob as _g
    if _g.glob(ctl):
        sel = (f"SELECT m.*, k.phat_ctl0, k.phat_ctl1, k.phat_ctl3 FROM phat_models_src m JOIN read_parquet('{ctl}') k "
               f"USING (chrom, pos, ref_g, alt_g)")
    else:
        sel = "SELECT * FROM phat_models_src"
    con.execute(f"COPY ({sel} ORDER BY chrom, pos) TO '{mat}.tmp' (FORMAT parquet)"); os.replace(f"{mat}.tmp", mat)
    n = con.execute(f"SELECT count(*), count(*) FILTER (WHERE phat_caps24 IS NULL OR phat_maps IS NULL OR phat_imaps IS NULL) FROM '{mat}'").fetchone()
    nf = con.execute(f"SELECT count(*) FROM read_parquet('{D}/phat_final_chr*.parquet') WHERE chrom NOT IN ('X', 'Y')").fetchone()[0]
    assert n[0] == nf and n[1] == 0, ("phat_models does not cover every autosomal phat_v1 SNV", n, nf)
    print(f"final_phat: wrote {mat} ({n[0]:,} SNVs)", flush=True)
