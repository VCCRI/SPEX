#!/usr/bin/env python3
"""Build the per-SNV input table of the phat pipeline (ie_common.SRC) directly from the gnomAD v4.1 genome base table,
without variant-effect score joins.
Filters: filters == 'PASS', AF > 0, AN >= 0.8 x expected AN, where expected AN by an_expected
is 2 (XX + XY), XY + 2 XX or XY with XX = 38,942 and XY = 37,273 (gnomAD v4.1 genomes). Columns written (those the pipeline reads):
chrom (no 'chr'), pos, ref_g, alt_g (genomic alleles from `alleles`), context, ref, alt (strand-collapsed, as the base table),
methylation_level, AC, worst_csq_all. worst_csq_all is set to NULL for non-gene-body consequences (intergenic, upstream, downstream,
regulatory region, TF binding site) and where the base table has none.
  build_snv_table.py <base_table.tsv.bgz> <out.parquet> [--compare <existing SNV table parquet>]
--compare: report rows only in one table and column disagreements on the shared rows (by chrom, pos, ref_g, alt_g)."""
import argparse, gzip, os, time, duckdb
XX, XY = 38942, 37273
AN_MIN = {2 * (XX + XY): 0.8 * 2 * (XX + XY), XY + 2 * XX: 0.8 * (XY + XX * 2), XY: 0.8 * XY}
NON_GENE_BODY = ("intergenic_variant", "upstream_gene_variant", "downstream_gene_variant", "regulatory_region_variant", "TF_binding_site_variant")
TYPES = {"methylation_level": "INTEGER", "AC": "BIGINT", "AN": "BIGINT", "AF": "DOUBLE", "an_expected": "BIGINT"}
COLS = ["chrom", "pos", "ref_g", "alt_g", "context", "ref", "alt", "methylation_level", "AC", "worst_csq_all"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("--compare"); a = ap.parse_args()
    t0 = time.time(); con = duckdb.connect(); con.execute(f"SET threads={int(os.environ.get('PBS_NCPUS', '4'))}")
    if os.environ.get("SNV_MEM_GB"): con.execute(f"SET memory_limit='{os.environ['SNV_MEM_GB']}GB'")
    if os.environ.get("SNV_TMP"): con.execute(f"SET temp_directory='{os.environ['SNV_TMP']}'")
    con.execute("SET preserve_insertion_order=false")
    with gzip.open(a.base, "rt") as f: cols = f.readline().rstrip("\n").split("\t")
    assert "worst_csq_all" in cols, "base table without worst_csq_all (use the metadata base table)"
    spec = ", ".join(f"'{c}': '{TYPES.get(c, 'VARCHAR')}'" for c in cols)
    an_case = " ".join(f"WHEN {k} THEN {v!r}" for k, v in AN_MIN.items()); ngb = ", ".join(f"'{c}'" for c in NON_GENE_BODY)
    con.execute(f"""COPY (SELECT replace(split_part(locus, ':', 1), 'chr', '') AS chrom, CAST(split_part(locus, ':', 2) AS INTEGER) AS pos,
          json_extract_string(alleles, '$[0]') AS ref_g, json_extract_string(alleles, '$[1]') AS alt_g, context, ref, alt, methylation_level, AC,
          CASE WHEN worst_csq_all IN ({ngb}) THEN NULL ELSE worst_csq_all END AS worst_csq_all
        FROM read_csv('{a.base}', delim='\t', header=true, nullstr='NA', compression='gzip', columns={{{spec}}})
        WHERE filters = 'PASS' AND AF > 0 AND AN >= (CASE an_expected {an_case} END)
        ORDER BY chrom, pos, ref_g, alt_g) TO '{a.out}.tmp' (FORMAT parquet)""")
    os.replace(f"{a.out}.tmp", a.out)
    n = con.execute(f"SELECT count(*) FROM '{a.out}'").fetchone()[0]; print(f"wrote {a.out}: {n:,} SNVs, {time.time() - t0:.0f} s", flush=True)
    dup = con.execute(f"SELECT count(*) FROM (SELECT chrom, pos, ref_g, alt_g FROM '{a.out}' GROUP BY ALL HAVING count(*) > 1)").fetchone()[0]
    print(f"duplicate keys: {dup:,}", flush=True)
    if dup: raise SystemExit(f"{dup:,} duplicate (chrom, pos, ref_g, alt_g) keys")
    if a.compare:
        k = "chrom, pos, ref_g, alt_g"
        only_new = con.execute(f"SELECT count(*) FROM (SELECT {k} FROM '{a.out}' EXCEPT SELECT {k} FROM '{a.compare}')").fetchone()[0]
        only_old = con.execute(f"SELECT count(*) FROM (SELECT {k} FROM '{a.compare}' EXCEPT SELECT {k} FROM '{a.out}')").fetchone()[0]
        print(f"compare with {a.compare}: only in new {only_new:,}; only in existing {only_old:,}", flush=True)
        dif = ", ".join(f"count(*) FILTER (WHERE n.{c} IS DISTINCT FROM o.{c}) AS {c}" for c in COLS[4:])
        r = con.execute(f"SELECT count(*) AS shared, {dif} FROM '{a.out}' n JOIN '{a.compare}' o USING ({k})").df()
        print("shared rows and per-column disagreements:\n" + r.T.to_string(header=False), flush=True)
        if only_old:
            print(con.execute(f"""SELECT chrom, count(*) n FROM (SELECT {k} FROM '{a.compare}' EXCEPT SELECT {k} FROM '{a.out}')
                                 GROUP BY chrom ORDER BY n DESC LIMIT 10""").df().to_string(index=False))
        if only_new:
            print(con.execute(f"""SELECT chrom, count(*) n FROM (SELECT {k} FROM '{a.out}' EXCEPT SELECT {k} FROM '{a.compare}')
                                 GROUP BY chrom ORDER BY n DESC LIMIT 10""").df().to_string(index=False))

if __name__ == "__main__":
    main()
