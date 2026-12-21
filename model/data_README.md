# Input data

Paths are those on the machine where the model was built; the scripts read them as constants.

## gnomAD
- gnomAD v4.1 genome base table, one row per gnomAD genome SNV site including AC 0 (649,026,512 rows):
  `data/gnomad_pipeline/base_table/gnomad_v4.1_genomes_base_table_all_20261011_methfix.parquet` (path in `build_sites.BASE`).
  Columns: locus, alleles, context (3-mer), ref, alt (folded), methylation_level, mu, worst_csq, protein_coding, coverage, AC, AN, AF,
  an_expected, filters, methylation_level_bed, bed_missing. Singleton = AC 1. Wider sequence context comes from the reference FASTA.
  Gene, LoF and MANE consequence columns are in `gnomad_v4.1_genomes_base_table_meta_all_20261014.tsv.bgz`.
- gnomAD v4.1 genome sites VCFs (per-ancestry AC / AN), per chromosome, tabix indexed.

## Methylation
- The model uses the per-CpG gnomAD methylation score 0-15 from the methylation BED (both C and G listed, BED start = pos - 1), with
  sparse levels merged from the data. The base table's `methylation_level` (an older 3-level context-table cut) and
  `methylation_level_bed` (the BED score binned 0 / 1-5 / >= 6) are not used for modelling.

## De novo mutations
- denovo-db v1.6.1 (non-SSC and SSC files, hg19): `prep_tracks.py` keeps genome-sequenced studies and autosomal SNVs, lifts them to
  GRCh38 and writes `data/tracks/dnm.parquet` (one row per sample x site). `dnm_ssc_exome_addback.py` adds the SNVs that denovo-db
  lists only under the SSC exome studies for children whose genome rows are in the set.

## Environment
- Python 3.12.1 venv with pyarrow, polars, numpy, pandas and scipy; versions in `requirements.txt`.
