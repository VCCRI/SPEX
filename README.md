# SPEX: expected singleton proportions for gnomAD v4.1 SNVs, and CAPS

SPEX gives, for every possible SNV at callable autosomal positions of GRCh38, `phat`: the expected proportion of singletons
(allele count 1) among gnomAD v4.1 genome SNVs in the absence of selection. CAPS of a set of observed SNVs is the mean of observed
singleton status minus `phat`. This repository holds the `spex` tool for scoring your own variant sets, the code that fits and
applies SPEX, and the scripts behind the figures and tables of the SPEX paper.

## The model

Each possible SNV has one of three outcomes in gnomAD v4.1 genomes: not observed, observed once, or observed more than once.
Layer A models the mutation rate at the site and layer B the probability that a mutation is seen as a singleton. Both are fitted
by maximum likelihood on a neutral reference of intergenic sites and deep intronic sites. Because that reference has no exonic
sites, the rate in exons and within 500 bp of them is set from de novo mutations. Every number in the paper is held out by
chromosome parity; the released values are fitted on all autosomes. Details are in the paper's Methods and Supplementary
Section S1.

## Using spex

`spex` computes CAPS for sets of variants or regions. It needs Python >= 3.9 and about 3.3 GB of data.

```
pip install git+https://github.com/VCCRI/SPEX
spex download --data ~/spex_data          # 22 parquet files, md5-checked
export SPEX_DATA=~/spex_data
spex score --vcf my_variants.vcf.gz -o caps.tsv                     # one set
spex score --vcf my_variants.vcf.gz --group-info SET -o caps.tsv    # CAPS per value of INFO/SET
spex score --bed my_regions.bed --bed-groups -o caps.tsv            # every gnomAD SNV in the regions, per 4th-column name
spex score --tsv my_variants.tsv --group-col set -o caps.tsv        # TSV with header chrom, pos, ref, alt
```

The output has one row per group: n, singletons, expected (sum of phat), caps, and a 95% CI (lo, hi) from a bootstrap over 1 Mb
blocks. `--per-variant FILE` also writes the matched SNVs with phat, singleton status and filter flags.

Notes:
- Your file only defines the set. Each SNV is looked up in gnomAD v4.1 genomes and scored from gnomAD's own data, so genotypes
  and allele frequencies in your file are ignored.
- SNVs absent from gnomAD v4.1 genomes are dropped and counted. Sets defined by annotation (regions, element classes, predictor
  calls) suit spex best. A cohort's own calls do not, because most of their rare variants are absent from gnomAD.
- GRCh38 autosomal SNVs only. Positions where gnomAD has a different REF are counted separately, which usually means the wrong
  build.
- By default spex applies the filters the model was fitted with (no low-complexity region, coverage 25-42, REF = ancestral
  allele, no N within 5 bp). `--no-filters` turns them off, which is not recommended.
- The 95% CI half-width is roughly 0.03 for 1,000 SNVs, 0.01 for 10,000 and 0.003 for 100,000.

Tests: `pip install -e ".[test]"` then `python -m pytest tests/` (synthetic data, no download).

## Repository layout

| Path | Contents |
|---|---|
| `spex/`, `tests/`, `pyproject.toml` | the `spex` tool |
| `model/` | fitting and applying SPEX (`model/README.md`) |
| `paper/` | analysis and figure scripts for the paper, with the tables behind each figure (`paper/README.md`) |
| `src/`, `scripts/` | upstream pipeline: SNV table, strata, filter flags, comparison models, input downloads (`src/README.md`) |

Per-SNV values and the `spex` data files are on Zenodo: [Zenodo DOI].

## Licence

MIT (`LICENSE`).

## Citation

Paper reference to follow.
