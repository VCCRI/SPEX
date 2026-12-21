# Scripts for the SPEX paper

`analysis/` holds the scripts that compute CAPS from per-SNV values (run on NCI Gadi, with its paths). `figures/` holds the figure
scripts and the summary tables they read; every figure except Fig. 4 and Supplementary Fig. S6 can be redrawn from this directory alone (`cd figures && python make_fig_<name>.py`; matplotlib, pandas, numpy);
those two also need the Lord et al. table (below). Fonts: Nimbus Sans if installed, otherwise matplotlib's fallback. Per-SNV inputs come from `model/`
(SPEX values) and `src/` (filter flags, strata); the large per-position splice table is on Zenodo.

| Paper item | Figure script (`figures/`) | Table read | Made by |
|---|---|---|---|
| Fig. 2 (classes earlier models exclude) | `make_fig_excluded.py` | `fig_caps_models_final.tsv`, `strand_models.tsv`, `fig_excluded_dnm_strand.tsv` | `analysis/caps_models_final.py`, `analysis/strand_models.py`, `src/ie_phatstrand.py` |
| Supplementary Fig. S1 (CAPS by variant class, four models) | `make_fig_caps_models.py` | `fig_caps_models_final_x.tsv` | `analysis/caps_models_final_x.py` |
| Fig. 3 (exonic rate) | `make_fig4_exon_rate.py` | `fig4_three_models.tsv` | `model/` (see `model/README.md`) |
| Fig. 4 (splice region) | `make_fig_splice_bins.py` | `splice_bins_caps.tsv`, `splice_span_v2_caps.tsv` | `splice_bins_tables.py` on `splice_bins_v3.tsv.gz` (Zenodo; `analysis/splice_bins_v3.py`); `splice_span_tables.py` on `splice_span_v2.tsv` (`analysis/splice_span_v2.py`) |
| Supplementary Fig. S4 (filters) | `make_fig_filters.py` | as Fig. 2 | as Fig. 2 |
| Supplementary Figs. S3 (methylation source), S5 (de novo rate near exons) | `make_figures_supp.py` | `imaps_run/methsrc/*.tsv`, `imaps_run/nearexon_1d/*.tsv`, `imaps_run/txdist/t1_dnm.tsv` (or set `IMAPS_RUN`) | `src/ie_methsrc.py`, `src/ie_nearexon_dnm3.py`, `src/ie_txdist.py` |
| Supplementary Fig. S2 (LOEUF) | `make_fig_loeuf.py` | `caps_loeuf_x.tsv` | `analysis/caps_loeuf_x.py` |
| Supplementary Fig. S6 (Lord et al. 2019 positions) | `make_fig_lord_positions.py` | `lord_compare.tsv` | `lord_compare.py` on `splice_bins_v3.tsv` and the Lord et al. table (below) |
| Text: 5' UTR | none | `utr5_caps.tsv` | `analysis/utr5_caps.py` |
| Text: exon-to-intron span | none | `splice_span_v4.tsv.gz` (gunzip first) | `analysis/splice_span_v4.py` |
| Tables S2, S3 (de novo O/E), Table S4, S5 | none | `model/` and `strand_models.tsv` | `model/`, `analysis/strand_models.py` |

External inputs not in this repository:
- Lord et al. 2019 MAPS by splice position, for `lord_compare.py` and `make_fig_splice_bins.py`:
  `mkdir -p ../sources/lord2019 && curl -L -o ../sources/lord2019/MAPS_FS10_combined_to_CI.txt https://raw.githubusercontent.com/JLord86/DDD_Splicing/master/Figure1_MAPS_Deficit/plotting/MAPS_FS10_combined_to_CI.txt`
  (run from `figures/`).
- SpliceAI reference scores of annotated splice sites (`genome_wide_annotated_sites_scores.txt`, read by `analysis/splice_*`;
  columns CHROM, GENE, POS, STRAND, SITE_TYPE, SOURCE, SCORE): on Zenodo with the SPEX data ([Zenodo DOI]).
- The per-SNV export tables of `model/` (`work/export_*`, `work/v1ss/obs_chr*.parquet`) and gnomAD v4.1 LOEUF.

Models in the tables: SPEX (labelled V1ss or V1 in older column values), SPEX neutral fit only (C11), SPEX fitted jointly with
de novo mutations (V4), and the refitted MAPS-, CAPS-2024- and iMAPS-style models. Filter-passing rows are `ie == 2` or `pass`.
