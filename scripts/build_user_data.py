#!/usr/bin/env python3
"""Build the per-SNV data files read by the spex tool (one parquet per autosome) from three per-SNV tables of the pipeline:
  obs_chr<N>.parquet       (SPEX on observed SNVs: pos, alt_g 0-3 = A C G T, phat_ho, phat_rel)
  phat_v2_chr<N>.parquet   (observed SNVs with genomic alleles: chrom, pos, ref_g, alt_g, ...; used for ref only)
  ext/chr<N>.parquet       (pos, ref, alt strand-collapsed, s1, coverage, lcr, gapc, nwin, anc_ok, ...)
Columns written: pos INTEGER, ref, alt (genomic alleles, GRCh38 + strand), phat FLOAT (SPEX phat_rel, release de novo offsets),
s1 BOOLEAN (singleton, AC 1), pass BOOLEAN (fit filters: not LCR, not gap / centromere, coverage 25-42, no N within +-5 bp,
reference = ancestral). One row per SPEX observed SNV: each must match one phat_v2 row and one ext row (asserted by row count
and uniqueness). Sorted by pos, ref, alt. Env UD_CHROMS (e.g. 21) limits the run to those chromosomes (test; manifest then
MANIFEST_partial.tsv). Also writes MANIFEST.tsv (file, rows, singletons, pass, md5).
  build_user_data.py <SPEX obs dir> <phat_v2 dir> <ext dir> <out dir>"""
import hashlib, os, sys, time, duckdb
FILT = "NOT e.lcr AND NOT e.gapc AND e.coverage BETWEEN 25 AND 42 AND NOT e.nwin AND e.anc_ok"
COLLAPSE = "CASE WHEN p.ref_g IN ('A', 'C') THEN p.alt_g ELSE translate(p.alt_g, 'ACGT', 'TGCA') END"

def md5(f):
    h = hashlib.md5()
    with open(f, "rb") as x:
        for b in iter(lambda: x.read(1 << 24), b""): h.update(b)
    return h.hexdigest()

def main():
    vdir, pdir, edir, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
    con = duckdb.connect(); con.execute(f"SET threads={int(os.environ.get('PBS_NCPUS', '4'))}")
    if os.environ.get("UD_MEM_GB"): con.execute(f"SET memory_limit='{os.environ['UD_MEM_GB']}GB'")
    man = ["file\trows\tsingletons\tpass\tmd5"]
    for c in [int(x) for x in os.environ.get("UD_CHROMS", ",".join(map(str, range(1, 23)))).split(",")]:   # UD_CHROMS for a test run
        t0 = time.time(); V = f"{vdir}/obs_chr{c}.parquet"; P = f"{pdir}/phat_v2_chr{c}.parquet"; E = f"{edir}/chr{c}.parquet"
        o = f"{out}/spex_gnomad41_chr{c}.parquet"
        n_v = con.execute(f"SELECT count(*) FROM '{V}'").fetchone()[0]
        assert con.execute(f"SELECT count(*) FILTER (WHERE alt_g IS NULL OR alt_g NOT IN (0, 1, 2, 3) OR phat_rel IS NULL OR isnan(phat_rel)) FROM '{V}'").fetchone()[0] == 0, V
        assert con.execute(f"SELECT count(*) FILTER (WHERE chrom != '{c}') FROM '{P}'").fetchone()[0] == 0, f"chr{c}: chrom mismatch in {P}"
        con.execute(f"""COPY (SELECT p.pos, p.ref_g AS ref, p.alt_g AS alt, CAST(v.phat_rel AS FLOAT) AS phat, e.s1 = 1 AS s1,
                coalesce(({FILT}), false) AS pass
            FROM '{V}' v JOIN '{P}' p ON p.pos = v.pos AND p.alt_g = ['A', 'C', 'G', 'T'][v.alt_g + 1]
            JOIN '{E}' e ON e.pos = p.pos AND e.alt = {COLLAPSE}
            ORDER BY p.pos, p.ref_g, p.alt_g) TO '{o}.tmp' (FORMAT parquet, COMPRESSION zstd)""")
        n, dup, nul, s1, ps = con.execute(f"""SELECT count(*), count(*) - count(DISTINCT (pos, alt)),
            count(*) FILTER (WHERE phat IS NULL OR s1 IS NULL OR ref NOT IN ('A','C','G','T') OR alt NOT IN ('A','C','G','T') OR ref = alt),
            count(*) FILTER (WHERE s1), count(*) FILTER (WHERE pass) FROM read_parquet('{o}.tmp')""").fetchone()
        if not (n == n_v and dup == 0 and nul == 0):
            os.remove(f"{o}.tmp"); raise SystemExit(f"chr{c}: {dict(out=n, spex=n_v, dup=dup, bad=nul)}")
        os.replace(f"{o}.tmp", o); man.append(f"{os.path.basename(o)}\t{n}\t{s1}\t{ps}\t{md5(o)}")
        print(f"chr{c}: {n:,} SNVs, {s1:,} singletons, {ps:,} pass, {os.path.getsize(o) / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)
    open(f"{out}/MANIFEST{'_partial' if os.environ.get('UD_CHROMS') else ''}.tsv", "w").write("\n".join(man) + "\n")

if __name__ == "__main__":
    main()
