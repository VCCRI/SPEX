# Upstream pipeline (`src/`)

These scripts build the per-SNV inputs that SPEX (`../model/`) and the paper's analyses read, fit the MAPS-, CAPS-2024- and
iMAPS-style comparison models, and make the de novo and methylation tables behind several supplementary figures.

The scripts were run on NCI Gadi and contain its paths (`ie_common.py` holds most of them). Edit those paths to run elsewhere.
Python 3.12 with `../requirements.txt`; UCSC `liftOver`.

## Inputs

- **gnomAD v4.1 genome SNV table.** A table of gnomAD v4.1 genome SNVs (PASS, AF > 0, AN at least 80% of expected; 557,316,847
  SNVs) is built by `build_snv_table.py <base table> <out.parquet>` from a per-SNV export of the gnomAD v4.1 genome Hail tables
  (columns locus, alleles, context, ref, alt, methylation_level, coverage, AC, AN, AF, an_expected, filters, worst_csq_all,
  gene_ids_all, n_genes_all). The Hail export itself is not included.
- **Public files.** `../scripts/download_inputs.sh <data dir>` downloads them, and `../scripts/derived_inputs.sh <data dir>` makes
  the hg38 H3K9me3 peaks.

| Input | Source | Used by |
|---|---|---|
| GRCh38 reference | Broad hg38 bundle | ie_common, build_strata |
| Methylation | gnomAD methylation_sites BED (Chen et al. 2024) | ie_bins, ie_meth, ie_methsrc |
| GENCODE v49 (v32 for the iMAPS intergenic set) | GENCODE | ie_bins, build_strata, ie_prep |
| GTEx v8 gene median TPM | GTEx | ie_bins, build_strata |
| CpG islands, DNase clusters, gaps, centromeres | UCSC hg38 | ie_prep, build_strata |
| H3K9me3 peaks | Roadmap Epigenomics E062, lifted to hg38 | ie_prep |
| Low-complexity regions | LCRFromHengHg38 (gnomAD) | ie_prep |
| Ancestral alleles | Ensembl GRCh38 ancestor | ie_extract |
| De novo mutations | denovo-db v1.6.1, lifted to hg38 | ie_denovo |
| Testis WGBS | ENCODE ENCFF715DMX, ENCFF638QVP | ie_methsrc |
| phastCons, recombination, Repli-seq | UCSC hg38; deCODE 2019; UW Repli-seq | build_strata |

## Steps

| Step | Command | Output |
|---|---|---|
| Strata | `strand_phat/build_strata.py <base table> strata.parquet` | per-SNV strata (region, phastCons, CpG island, recombination, replication timing, GC, gene strand, TSS distance, testis expression) |
| Intervals | `ie_prep.py` | `data/intervals.npz` (filters and region masks) |
| Extract | `ie_extract.py <out> <chroms>` | `chr<N>.parquet`: one row per SNV with context, singleton status, coverage and filter flags (low-complexity region, ancestral REF, N in window) |
| De novo mutations | `ie_denovo.py <out>` | de novo SNVs on GRCh38 with study labels |
| Comparison models | `ie_baselines.py fit <ext> <out>`, then `ie_baselines.py apply <ext> <out> <imaps fit> <chroms>` | MAPS- and CAPS-2024-style tables and per-SNV values of all three comparison models |
| iMAPS exclusions | `ie_imapsexcl.py part <ext> <out> <chroms>`, then `ie_imapsexcl.py summary <out>` | share of SNVs that iMAPS's rules exclude (Fig. 2) |
| De novo strand | `ie_phatstrand.py <ext> <apply> <denovo> <out>` | de novo counts by transcribed strand (Fig. 2) |
| Methylation source | `ie_methsrc.py <ext> <out>` | gnomAD BED and testis WGBS compared (Supplementary Fig. S3) |
| De novo rate near exons | `ie_nearexon_dnm3.py <out>`, `ie_txdist.py` | Supplementary Fig. S5 |

The filters used to fit SPEX and applied by default in `spex` (no low-complexity region, coverage 25-42, REF = ancestral allele, no
N within 5 bp) are the flags written by `ie_extract.py`.
