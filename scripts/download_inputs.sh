#!/bin/bash
# Download the public inputs of the upstream pipeline (src/) into a data directory.
#
#   scripts/download_inputs.sh <DATA_DIR> [<EXT_DIR>]
#
# DATA_DIR  holds the inputs read through ie_common.DATA.
# EXT_DIR   plays the role of strand_phat/ext/ (tracks read by src/strand_phat/build_strata.py); default <DATA_DIR>/strand_phat_ext.
#
# File names below are the ones the scripts open. Every URL was checked: HTTP 200 and the same size (or, where noted,
# the same content) as the file the pipeline used. The H3K9me3 liftOver is made by scripts/derived_inputs.sh.
# Large files: gnomAD methylation BED 1.4 GB, Ensembl ancestor 0.86 GB, ENCODE WGBS 2 x ~0.65 GB. gnomAD v4.1 itself is not
# downloaded here (see src/README.md, "Upstream inputs").
set -euo pipefail
D=${1:?usage: download_inputs.sh <DATA_DIR> [<EXT_DIR>]}
E=${2:-$D/strand_phat_ext}
mkdir -p "$D" "$E"
get() {  # get <url> <out file>; skips files that already exist
  [ -s "$2" ] && { echo "have $2"; return; }
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 5 -C - -o "$2.part" "$1" && mv "$2.part" "$2"
}
UCSC=https://hgdownload.soe.ucsc.edu/goldenPath
GNOMAD=https://storage.googleapis.com/gcp-public-data--gnomad/resources/grch38

# ---- Reference genome (GRCh38, Broad bundle; ie_common.FA, build_strata.FASTA). Needs a .fai index next to it.
get https://storage.googleapis.com/gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta "$D/Homo_sapiens_assembly38.fasta"
get https://storage.googleapis.com/gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta.fai "$D/Homo_sapiens_assembly38.fasta.fai"

# ---- gnomAD resources
# methylation BED, all autosomes (expected size 1,432,809,675 bytes)
get $GNOMAD/methylation_sites/methylation.bed "$D/methylation.bed"
test "$(stat -c %s "$D/methylation.bed")" -eq 1432809675 || echo "WARNING methylation.bed size differs from the file used (1432809675)"
# chrX methylation (only used by a side check, xcheck.py, not in this release)
# get $GNOMAD/methylation_sites/methylation_chrX.bed "$D/methylation_chrX.bed"
# low-complexity regions (Heng Li), as distributed by gnomAD
get $GNOMAD/lcr_intervals/LCRFromHengHg38.txt "$D/LCRFromHengHg38.txt"

# ---- Ensembl GRCh38 ancestral genome (862,180,990 bytes, dated 2022-03-19; identical in Ensembl releases 106-115; pinned to 115)
get https://ftp.ensembl.org/pub/release-115/fasta/ancestral_alleles/homo_sapiens_ancestor_GRCh38.tar.gz "$D/homo_sapiens_ancestor_GRCh38.tar.gz"
if [ ! -d "$D/homo_sapiens_ancestor_GRCh38" ]; then               # extract to a temporary dir so an interrupted run is redone
  rm -rf "$D/.anc_tmp"; mkdir -p "$D/.anc_tmp"
  tar --no-same-owner -xzf "$D/homo_sapiens_ancestor_GRCh38.tar.gz" -C "$D/.anc_tmp"
  mv "$D/.anc_tmp/homo_sapiens_ancestor_GRCh38" "$D/" && rmdir "$D/.anc_tmp"
fi

# ---- UCSC hg38 tables 
get $UCSC/hg38/database/cpgIslandExtUnmasked.txt.gz "$D/cpgIslandExtUnmasked.txt.gz"
get $UCSC/hg38/database/wgEncodeRegDnaseClustered.txt.gz "$D/wgEncodeRegDnaseClustered.txt.gz"
get $UCSC/hg38/database/gap.txt.gz "$D/gap.txt.gz"
get $UCSC/hg38/database/centromeres.txt.gz "$D/centromeres.txt.gz"
get $UCSC/hg19/liftOver/hg19ToHg38.over.chain.gz "$D/hg19ToHg38.over.chain.gz"

# ---- Roadmap Epigenomics E062 H3K9me3 peaks (hg19; lifted to hg38 below)
get https://egg2.wustl.edu/roadmap/data/byFileType/peaks/consolidated/broadPeak/E062-H3K9me3.broadPeak.gz "$D/E062-H3K9me3.broadPeak.gz"
# hg19 -> hg38 lift: scripts/derived_inputs.sh

# ---- GENCODE (v49 here is recompressed relative to the copy used; decompressed content identical, md5 c42cae7d831d1583e5ca4c1dc932a293)
get https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_32/gencode.v32.annotation.gtf.gz "$D/gencode.v32.annotation.gtf.gz"
get https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.annotation.gtf.gz "$D/gencode.v49.annotation.gtf.gz"

# ---- GTEx
# v8 gene median TPM
get https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz \
    "$D/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"

# ---- ENCODE adult testis WGBS bedMethyl, GRCh38 (ie_methsrc.py)
for a in ENCFF715DMX ENCFF638QVP; do   # (ENCODE answers HEAD with 403; GET redirects to S3 and works)
  get https://www.encodeproject.org/files/$a/@@download/$a.bed.gz "$D/dl_encode_testis/$a.bed.gz"
done

# ---- De novo mutations: denovo-db v1.6.1 (hg19)
get https://denovo-db.gs.washington.edu/denovo-db.non-ssc-samples.variants.tsv.gz "$D/denovo-db.non-ssc.tsv.gz"
get https://denovo-db.gs.washington.edu/denovo-db.ssc-samples.variants.tsv.gz "$D/dl_ssc/denovo-db.ssc-samples.variants.tsv.gz"

# ---- strand_phat tracks for src/strand_phat/build_strata.py (expects them under <dir of build_strata.py>/ext/)
# (UCSC hg38 cpgIslandExt, phastConsElements100way, gbdb recombAvg.bw; hg19 encodeDCC UW Repli-seq WaveSignalRep1 x 11 cell lines;
#  hg19ToHg38 chain.)
get $UCSC/hg38/database/cpgIslandExt.txt.gz "$E/cpg_island/cpgIslandExt.txt.gz"
get $UCSC/hg38/database/phastConsElements100way.txt.gz "$E/phastcons/phastConsElements100way.txt.gz"
get https://hgdownload.soe.ucsc.edu/gbdb/hg38/recombRate/recombAvg.bw "$E/recomb/recombAvg.bw"
get $UCSC/hg19/liftOver/hg19ToHg38.over.chain.gz "$E/liftover/hg19ToHg38.over.chain.gz"
for c in Bg02es Bj Gm12878 Helas3 Hepg2 Huvec Imr90 K562 Mcf7 Nhek Sknsh; do
  get $UCSC/hg19/encodeDCC/wgEncodeUwRepliSeq/wgEncodeUwRepliSeq${c}WaveSignalRep1.bigWig "$E/repliseq/wgEncodeUwRepliSeq${c}WaveSignalRep1.bigWig"
done
echo "done: $D ($E)"
