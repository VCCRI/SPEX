"""CAPS of query variant sets from the per-SNV data files (spex_gnomad41_chr<N>.parquet: pos, ref, alt, phat, s1, pass).

CAPS = sum(s1 - phat) / n over the SNVs of the set that are observed in gnomAD v4.1 genomes, s1 = 1 for a singleton (AC 1).
95% CI: bootstrap over 1 Mb genomic blocks (block = chromosome and pos // 1,000,000), 500 replicates, seed 7. No CI for a group in
fewer than 5 blocks. Fit filters (pass) are applied by default."""
import os
import sys
import numpy as np
import pandas as pd
import duckdb

DATA_PREFIX = "spex_gnomad41_chr"
MINBLK = 5
COLS = ["grp", "chrom", "pos", "ref", "alt", "phat", "s1", "pass"]


def data_file(data_dir, chrom):
    return os.path.join(data_dir, f"{DATA_PREFIX}{chrom}.parquet")


def check_data(data_dir):
    if not data_dir:
        raise SystemExit("spex: no data directory: use --data DIR or set SPEX_DATA (get the files with `spex download --data DIR`)")
    miss = [c for c in range(1, 23) if not os.path.exists(data_file(data_dir, c))]
    if miss:
        raise SystemExit(f"spex: {data_dir}: missing data for chromosome(s) {', '.join(map(str, miss))} (run `spex download --data {data_dir}`)")


def lookup_variants(v, data_dir, threads=4):
    """v: chrom, pos, ref, alt, grp (autosomal SNVs). Each SNV is kept once per group. Returns (matched rows, counts)."""
    n0 = len(v); v = v.drop_duplicates(["chrom", "pos", "ref", "alt", "grp"])
    n = {"duplicates removed": n0 - len(v)}
    con = duckdb.connect(); con.execute(f"SET threads={threads}"); parts = []; refdiff = 0
    for ch, x in v.groupby("chrom", sort=False):
        con.register("q", x[["pos", "ref", "alt", "grp"]].assign(pos=x.pos.astype(np.int64)))
        f = data_file(data_dir, ch)
        d = con.execute(f"""SELECT q.grp, '{ch}' AS chrom, q.pos, q.ref, q.alt, d.phat, d.s1, d.pass
            FROM q JOIN read_parquet('{f}') d ON d.pos = q.pos AND d.ref = q.ref AND d.alt = q.alt""").df()
        # unmatched query SNVs whose position is in the data with a different REF: a sign of the wrong genome build or strand
        refdiff += con.execute(f"""SELECT count(*) FROM q WHERE NOT EXISTS (SELECT 1 FROM read_parquet('{f}') d
                WHERE d.pos = q.pos AND d.ref = q.ref AND d.alt = q.alt)
            AND EXISTS (SELECT 1 FROM read_parquet('{f}') d WHERE d.pos = q.pos AND d.ref != q.ref)""").fetchall()[0][0]   # fetchall: duckdb 2 refuses new work on an unfinished result
        con.unregister("q"); parts.append(d)
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)
    n["not observed in gnomAD v4.1 genomes"] = len(v) - len(d)
    n["of which REF differs from gnomAD (wrong build or strand?)"] = int(refdiff)
    n["queried SNVs"] = len(v)
    return d[COLS], n


def lookup_regions(b, data_dir, threads=4):
    """b: chrom, start, end, grp (BED coordinates). Every gnomAD SNV with start < pos <= end, once per group."""
    con = duckdb.connect(); con.execute(f"SET threads={threads}"); parts = []
    for ch, x in b.groupby("chrom", sort=False):
        con.register("b", x[["start", "end", "grp"]].astype({"start": np.int64, "end": np.int64}))
        d = con.execute(f"""SELECT DISTINCT b.grp, '{ch}' AS chrom, d.pos, d.ref, d.alt, d.phat, d.s1, d.pass
            FROM b JOIN read_parquet('{data_file(data_dir, ch)}') d ON d.pos > b.start AND d.pos <= b."end" """).df()
        con.unregister("b"); parts.append(d)
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)
    return d[COLS], {"gnomAD SNVs in the regions": len(d)}


def caps_table(d, groups, filters=True, nboot=500, seed=7):
    """d: matched rows (COLS). groups: group names in output order (groups with no SNVs are reported with n 0).
    Returns (per-group table, number of rows removed by the fit filters)."""
    d = d.copy(); d["pass"] = d["pass"].astype(bool); nfail = int((~d["pass"]).sum())
    if filters:
        d = d[d["pass"]]
    d["bk"] = d.chrom.astype(str) + ":" + (d.pos.astype(np.int64) // 1_000_000).astype(str)
    bl = np.sort(d.bk.unique()); NB = len(bl); BI = pd.Index(bl); rng = np.random.default_rng(seed)
    W = np.vstack([np.ones(NB)] + [np.bincount(rng.integers(0, NB, NB), minlength=NB) for _ in range(nboot)]) if NB else np.ones((1, 0))
    G = dict(list(d.groupby("grp"))); rows = []
    for g in groups:
        x = G.get(g)
        if x is None or len(x) == 0:
            rows.append(dict(group=g, n=0, singletons=0, expected=0.0, caps=np.nan, lo=np.nan, hi=np.nan, blocks=0)); continue
        i = BI.get_indexer(x.bk); r = (x.s1.astype(np.float64) - x.phat.astype(np.float64)).to_numpy()
        wn = W @ np.bincount(i, minlength=NB); wr = W @ np.bincount(i, weights=r, minlength=NB)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = wr / wn
        nb = int(len(np.unique(i))); few = nb < MINBLK
        if few:
            print(f"spex: group {g}: {nb} blocks (< {MINBLK}), no CI", file=sys.stderr)
        rows.append(dict(group=g, n=len(x), singletons=int(x.s1.astype(int).sum()), expected=float(x.phat.astype(np.float64).sum()),
                         caps=c[0], lo=np.nan if few else np.nanpercentile(c[1:], 2.5),
                         hi=np.nan if few else np.nanpercentile(c[1:], 97.5), blocks=nb))
    return pd.DataFrame(rows), nfail
