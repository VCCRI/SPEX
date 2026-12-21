# SPEX model code

SPEX is V1ss. V1ss is the C11 neutral model refitted with a same-strand gene state, plus de novo offsets on layer A by
exon-distance bin x substitution class (V1 fine offsets), small RNA gene offsets and refitted CpG island levels:
- `phat_ho` is held out: chromosome c uses the fit trained on the other fold, `*_f{1 - c % 2}`, with that fold's offsets.
- `phat_rel` is the release value: the same fits with offsets from all de novos (offset set 2).
- Small RNA gene offsets (feature `srna`): tRNA body, tRNA flank 1-100 bp, snRNA / Pol III body, snRNA / Pol III flank, each
  log(O / Es) with no shrinkage, per fold for `phat_ho` and from all de novos for `phat_rel`.
- The CpG island levels of the layer-B island x substitution term are refitted on all N1 island sites.

Every script changes into its own directory and reads and writes `work/...`, `data/...` and `notes/...` relative to it. Scripts
import each other by module name, so they must sit in one directory. Gadi paths for shared inputs are left as they are; see
`data_README.md` for where the gnomAD and imaps_exact inputs live. Python packages are pinned in `requirements.txt`. The
`imaps_foldfit.py` step runs imaps_exact's own code in its own environment.

Conventions: N is a chromosome (1-22; chromosome loops are written `N in 1..22`), t is the training fold (0 or 1), h = 1 - t is
the held-out fold (`fold = chrom % 2`). Model names: C11 (neutral fit), C11ss (same-strand gene state), V1 (C11 + offsets),
V1ss (SPEX), C11dn = V4 (C11 terms refitted jointly with de novos), V5 (C11dn + offsets), C0 (3-mer x methylation table),
G2 and G5 (LightGBM on the C4 and C5 features), IMAPS (iMAPS-style refit).

## Scripts

| script | what it does |
|---|---|
| `cov_convert.py` | gnomAD v3.0.1 coverage summary to per-chromosome depth arrays |
| `prep_tracks.py` | regional tracks (recombination, replication timing, B values) onto a GRCh38 10-kb grid; de novo SNVs lifted to GRCh38 |
| `dnm_ssc_exome_addback.py` | SSC exome-listed de novo SNVs added back to the de novo set (`rows`, `track`, `offsets`) |
| `build_sites.py` | every callable autosomal SNV with its gnomAD v4.1 outcome, annotation flags and de novo count |
| `features.py` | integer feature codes (context, methylation, regional tracks, layer-B terms) and the 2% N1 sample |
| `features_x.py` | side table: ancestral allele, LCR, gene state, testis expression (also the reader helpers used by the fitter) |
| `features_cpgmc.py` | side table: CpG-transition interaction column |
| `build_featr.py` | side table: exon distance, CpG accessibility, region code |
| `build_dnsample.py` | de novo sample over all sites, for the joint de novo fit |
| `build_feat11.py` | C11 feature roots (gene state x class) |
| `build_dbc7.py` | side table with the exon-distance bin x class column used by the offsets (feat11v5) |
| `build_feat11ss.py` | V1ss gene state (same-strand overlaps treated as single genes) |
| `srna_cells.py` | small RNA gene cells (module used by `build_srna.py` and `srna_offsets.py`) |
| `build_srna.py` | adds the small RNA cell column to the V1ss side table |
| `fit_model.py` | three-outcome latent-mutation model fitter (`fit`, optional `--dn-data` joint de novo term) |
| `dnm_cells.py` | held-out de novo cells and log-likelihoods of the C11 exon-distance versions |
| `v1_export.py` | report on the C11 exon-distance versions; V1-family phat columns |
| `dnm_offsets.py` | V1 fine (and V5) offsets by exon-distance bin x class; per-SNV phat for every possible SNV |
| `build_syn.py` | training rows for V6a / V6b: the N1 sample plus synonymous SNVs |
| `make_v1_params.py` | V1 params = C11 params + de novo offsets |
| `make_v1ss_params.py` | V1ss params = C11ss params + de novo offsets |
| `srna_offsets.py` | small RNA gene de novo offsets on top of V1ss |
| `make_v1ss_srna_params.py` | adds the small RNA offset to the V1ss params |
| `island_extract.py` | observed island SNVs under V1ss, one chromosome |
| `island_refit.py` | refits and installs the CpG island levels of V1ss |
| `apply_eval.py` | applies a fitted model to a chromosome and writes block-level aggregates |
| `evaluate.py` | calibration, de novo and likelihood summaries from the aggregates |
| `score_imaps.py` | scores the iMAPS-style model on the held-out rows |
| `imaps_foldfit.py` | held-out parity refit of the iMAPS-style model |
| `export_caps.py` | per-SNV held-out phat and CAPS sums by variant class |
| `spex_obs.py` | V1ss phat for every observed SNV (`obs_chrN.parquet`) |
| `spex_all_sites.py` | V1ss on every possible SNV (`all_chrN.parquet`) |
| `annotate_genes.py` | MANE region flags and LOEUF decile per exported SNV |
| `caps_tables.py` | CAPS by class, region and LOEUF decile |
| `caps_regions.py` | CAPS for intronic / intergenic split by N1, and UTRs |
| `strand_caps.py` | CAPS on the classes iMAPS excludes (strand, CpG island, UTR / promoter) |
| `lof_split_caps.py` | CAPS of the loss-of-function class split by consequence |
| `dnm_study_oe.py` | CDS de novo O/E per study |
| `paper_pack.py` | number pack for one model (bias, llobs, de novo O/E by region) |
| `calib_size.py` | calibration by bias size per model, set and strata spec |
| `c0_baseline.py` | C0, the 3-mer x methylation table (MAPS / CAPS 2024-style row of the term table) |
| `gbm.py` | LightGBM benchmark (G2 with `specs/C4.json`, G5 with `specs/C5.json`) |
| `term_table.py` | held-out per-term table on N1: nested models C0 to V1ss and baselines |
| `v1_obs.py` | V1 per-observed-SNV file |
| `island_extract_comparison.py`, `island_refit_comparison.py` | CpG island level refit for C11, V1, V4, V5 |
| `dnm_cells_comparison.py` | held-out de novo cells for C11, V1, V4, V5 |
| `dnm_cells_spex.py` | held-out de novo cells for V1ss |
| `dnm_distance_report.py` | de novo O/E by exon distance and region, V1ss beside the others |
| `intron_caps_11_50.py` | CAPS of non-N1 intronic SNVs 11-50 bp from an exon |
| `intron_dist_caps.py` | CAPS of intronic SNVs by distance to the exon and donor / acceptor side |
| `fig4_three.py` | Fig. 4 values for C11, V1, V4 (and V1ss) |
| `exon_anchor.py` | exon anchor checks (offset binning, cohort sensitivity, de novo O/E by study) |

`specs/` holds the feature specs: `C11.json` for the SPEX and V4 fits, `C1` to `C10noB` for the nested rows of the term table
and for the G2 / G5 boosting features. `data/` holds the small RNA inputs: `pol3_snrna_genes_gencode49.tsv` and the fitted
`offsets_K0.tsv`.

## Run order

One command per line, from this directory.

### 1. Inputs
```
cov_convert.py
prep_tracks.py
dnm_ssc_exome_addback.py rows        (login node, seconds; after `prep_tracks.py`, see the note below)
dnm_ssc_exome_addback.py track
```
`rows` writes `work/q53/dnm_addback.parquet` first and then joins those rows to `work/v1fine` and `work/feat11`, which exist
only after steps 3 and 5. On a first run it stops at that join. `track` needs only the parquet it has already written.

### 2. Possible sites
```
build_sites.py --chrom N --out work/sites
features.py --gc-edges
```

### 3. Features
```
features.py --chrom N
features_x.py --chrom N
features_cpgmc.py --chrom N
build_featr.py --chrom N
build_dnsample.py --chrom N --slice 10000000
build_feat11.py N
build_dbc7.py N
build_feat11ss.py N
```

### 4. C11 fits and the V1 offsets
```
fit_model.py fit --data work/feat11/sample_chr*.parquet --spec specs/C11.json --out work/fit/C11_f{t} --fold-train t --tol 1e-8 --gtol 1e-6
dnm_cells.py N
v1_export.py
dnm_offsets.py offsets
make_v1_params.py                    (login node; reconstructed from the inline run, reproduces work/fit/V1_f{t})
```

### 5. SPEX parameters (V1ss)
```
fit_model.py fit --data work/feat11ss/sample_chr*.parquet --spec specs/C11.json --out work/fit/C11ss_f{t} --fold-train t --tol 1e-8 --gtol 1e-6
make_v1ss_params.py
```

### 6. Small RNA offset
`srna_offsets.py` reads pre-offset copies of the V1ss fits:
```
cp -r work/fit/V1ss_f0 work/fit/V1ss0_f0; cp -r work/fit/V1ss_f1 work/fit/V1ss0_f1
cp -r work/fit/V1ssrel_f0 work/fit/V1ssrel0_f0; cp -r work/fit/V1ssrel_f1 work/fit/V1ssrel0_f1
srna_offsets.py N
srna_offsets.py report 0
build_srna.py N
make_v1ss_srna_params.py
```

### 7. Island levels
```
island_extract.py N
island_refit.py fit
island_refit.py install
```
This must run after step 6. Rerunning `make_v1ss_params.py` or `make_v1ss_srna_params.py` drops the island levels.

### 8. Apply, export and the SPEX tables
The held-out iMAPS-style refit is needed by `score_imaps.py` (`imaps_foldfit.py` is run with its own environment, see the
header of the script; TRAIN is odd or even):
```
imaps_foldfit.py fit --train odd --out work/imaps_fold/train_odd
imaps_foldfit.py apply --fit work/imaps_fold/train_odd --out work/imaps_fold/train_odd/apply --chroms 2 4 6 8 10 12 14 16 18 20 22
imaps_foldfit.py fit --train even --out work/imaps_fold/train_even
imaps_foldfit.py apply --fit work/imaps_fold/train_even --out work/imaps_fold/train_even/apply --chroms 1 3 5 7 9 11 13 15 17 19 21
```
Then, with N in fold h (params `f{t}`, t = 1 - h; the iMAPS-style fit is `train_odd` for t = 1 and `train_even` for t = 0):
```
apply_eval.py --chrom N --params work/fit/V1ss_f{t}/params.json --model V1ss --held-val h --feat work/feat11ss --out work/eval_r
score_imaps.py --chrom N --held-val h --phat-dir work/imaps_fold/train_{odd|even}/apply --ours V1ss=work/fit/V1ss_f{t}/params.json --name IMAPS_v1ssall --slice 5000000 --feat work/feat11ss
score_imaps.py --chrom N --held-val h --phat-dir work/imaps_fold/train_{odd|even}/apply --ours V1ss=work/fit/V1ss_f{t}/params.json --name IMAPS_v1ss --slice 5000000 --pass-only --feat work/feat11ss
export_caps.py N V1ss work/export_v1ss work/feat11ss
export_caps.py N V1ssrel work/export_v1ssrel work/feat11ss
spex_obs.py N
spex_all_sites.py N
annotate_genes.py N                  (login node, per chromosome)
```
The tables, after all chromosomes are done:
```
evaluate.py summary --model V1ss --eval work/eval_r
evaluate.py summary --model V1ss_imapsrows --eval work/eval
evaluate.py summary --model V1ss_imapsrows_pass --eval work/eval
evaluate.py summary --model IMAPS_v1ssall --eval work/eval
evaluate.py summary --model IMAPS_v1ss_pass --eval work/eval
caps_tables.py v1ss
caps_tables.py v1ss pass
caps_regions.py v1ss
strand_caps.py v1ss
lof_split_caps.py v1ss
DNM_STUDY_OUT=notes/dnm_study_oe_V1ss.tsv dnm_study_oe.py V1ss
paper_pack.py V1ss
```

### 9. Comparison models
C11, V1 and V4 / V5 (Fig. 4, exon-distance tables). `apply_eval.py` is called as in step 8 with `--model`, `--params` and `--feat`
changed:
```
apply_eval.py --chrom N --params work/fit/C11_f{t}/params.json --model C11 --held-val h --feat work/feat11 --out work/eval_r
apply_eval.py --chrom N --params work/fit/V1_f{t}/params.json --model V1 --held-val h --feat work/feat11v5 --out work/eval_r
export_caps.py N V1 work/export_v1 work/feat11v5
export_caps.py N C8,C10B,C10noB work/export_q30 work/featr
export_caps.py N C11 work/export_q31 work/feat11
dnm_offsets.py N
v1_obs.py N
score_imaps.py --chrom N --held-val h --phat-dir work/imaps_fold/train_{odd|even}/apply --ours V1=work/fit/V1_f{t}/params.json --name IMAPS_v1all --slice 5000000 --feat work/feat11v5
score_imaps.py --chrom N --held-val h --phat-dir work/imaps_fold/train_{odd|even}/apply --ours V1=work/fit/V1_f{t}/params.json --name IMAPS_v1 --slice 5000000 --pass-only --feat work/feat11v5
caps_tables.py v1 pass
caps_tables.py v1
caps_regions.py v1
strand_caps.py v1
lof_split_caps.py v1
dnm_study_oe.py V1
paper_pack.py V1
```
V4 = C11dn, the joint de novo fit:
```
fit_model.py fit --data work/feat11/sample_chr*.parquet --dn-data work/feat11/dnsample_chr*.parquet --dn-weight 0.02 --spec specs/C11.json --out work/fit/C11dn_f{t} --fold-train t --tol 1e-8 --gtol 1e-6
dnm_cells.py N C11dn
v1_export.py work/q32_c11dn V4 joint de novo
dnm_offsets.py offsets C11dn
dnm_offsets.py N C11dn
apply_eval.py --chrom N --params work/fit/C11dn_f{t}/params.json --model C11dn --held-val h --feat work/feat11 --out work/eval_r
```
V6a and V6b, C11 with synonymous SNVs added to the training set (V6a: the N1 sample plus every possible synonymous SNV;
V6b: the N1 sample plus a 2% subset of them):
```
build_syn.py N
fit_model.py fit --data work/feat11s/sample_chr*.parquet --spec specs/C11.json --out work/fit/C11syna_f{t} --fold-train t --tol 1e-8 --gtol 1e-6
fit_model.py fit --data work/feat11s/sample_chr*.parquet --spec specs/C11.json --out work/fit/C11synb_f{t} --fold-train t --tol 1e-8 --gtol 1e-6 --ref inb
export_caps.py N C11syna,C11synb work/export_v6 work/feat11
```
Island levels for C11 and V4 (V1 and V5 take the levels of C11 and V4):
```
island_extract_comparison.py N
island_refit_comparison.py fit
island_refit_comparison.py patch 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22
```
Baselines (G2 = LightGBM on the C4 features, the default spec of `gbm.py`, with settings chosen per fold; G5 = LightGBM on the C5
features; `term_table.py` reads G5 from `work/eval_r/G5`, a link to `work/eval/G5`):
```
c0_baseline.py fit --train-fold t --out work/fit/C0_f{t}
c0_baseline.py apply --chrom N --params work/fit/C0_f{t}/params.json --model C0 --held-val h
gbm.py fit --train-fold 0 --out work/fit/Gt_lr0.1_nl31_f0 --learning-rate 0.1 --num-leaves 31 --patience 200 --max-rounds 5000
gbm.py fit --train-fold 1 --out work/fit/Gt_lr0.2_nl15_f1 --learning-rate 0.2 --num-leaves 15 --patience 200 --max-rounds 5000
gbm.py apply --chrom N --model-dir work/fit/Gt_lr0.1_nl31_f0 --name G2 --held-val 1      (odd N)
gbm.py apply --chrom N --model-dir work/fit/Gt_lr0.2_nl15_f1 --name G2 --held-val 0      (even N)
gbm.py fit --train-fold t --spec specs/C5.json --out work/fit/G5t_lr0.1_nl31_f{t} --learning-rate 0.1 --num-leaves 31 --patience 200 --max-rounds 5000
gbm.py apply --chrom N --model-dir work/fit/G5t_lr0.1_nl31_f{t} --name G5 --held-val h
```

### 10. Paper tables
```
dnm_cells_comparison.py N
dnm_cells_spex.py N
fig4_three.py
dnm_distance_report.py
intron_caps_11_50.py
intron_dist_caps.py
exon_anchor.py
term_table.py                        (login node; needs the apply_eval.py + evaluate.py summaries of the nested chain C0, C1, C2, C3, C5, C5i, C8, C10B, C10noB, C11, V1ss and the baselines IMAPS, IMAPS_ins, G2, G5)
calib_size.py --models C0,C1,C2,C3,C4,G2      (login node; writes notes/calibration_size_phat.md)
```
