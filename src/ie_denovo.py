#!/usr/bin/env python3
"""De novo check of the transcription-strand offsets (selection-free). denovo-db v1.6.1 non-SSC, genome-sequenced studies, SNVs,
deduplicated by sample x position x allele, hg19 -> hg38 (liftOver), ref checked against hg38. Region: positions inside exactly one GENCODE v49
gene body and > 50 bp from every v49 exon (as strata 'deep_intronic'), autosomes. Strand of the FOLDED ref base (A/C) relative to the gene,
testis TPM (GTEx v8 median) bins as ie_txstrand.py. Rate = DNMs / number of reference bases of that kind on that strand in the same region.
Output denovo_strand.tsv: change x TPM bin: coding and template counts, base counts, rate ratio template/coding with 95% CI (log-normal).
  ie_denovo.py <outdir>"""
import gzip, os, subprocess, sys, numpy as np, pandas as pd
sys.path.insert(0, "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact"); from ie_common import *  # noqa
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
GTF = "/g/data/jb96/steve/spliceai_patch/reference_files2/gencode.v49.annotation.gtf.gz"
GTEX = "/g/data/jb96/References_and_Databases/gtex/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
LO = "/g/data/jb96/steve/envs/savvi_rbp/bin/liftOver"; CHAIN = f"{DATA}/hg19ToHg38.over.chain.gz"
TPM = [1, 10, 50]; TL = np.array(["<1", "1-10", "10-50", ">=50"], dtype=object)
# --- de novo SNVs
with gzip.open(f"{DATA}/denovo-db.non-ssc.tsv.gz", "rt") as f: nskip = next(i for i, l in enumerate(f) if not l.startswith("##"))
dn = pd.read_csv(f"{DATA}/denovo-db.non-ssc.tsv.gz", sep="\t", skiprows=nskip, low_memory=False).rename(columns=lambda c: c.lstrip("#"))
dn = dn[(dn.SequenceType == "genome") & dn.Variant.str.match(r"^[ACGT]>[ACGT]$")].drop_duplicates(["SampleID", "Chr", "Position", "Variant"])
dn = dn[dn.Chr.astype(str).isin(AUTOS)]
print(f"genome SNV DNMs (dedup, autosomes): {len(dn):,} from {dn.SampleID.nunique():,} samples, {dn.StudyName.nunique()} studies", flush=True)
bed = f"{out}/dn_hg19.bed"; dn[["Chr", "Position", "Variant"]].assign(c="chr" + dn.Chr.astype(str), s=dn.Position - 1, e=dn.Position,
      n=np.arange(len(dn)).astype(str))[["c", "s", "e", "n"]].to_csv(bed, sep="\t", header=False, index=False)
subprocess.run([LO, bed, CHAIN, f"{out}/dn_hg38.bed", f"{out}/dn_unmapped.bed"], check=True)
lifted = pd.read_csv(f"{out}/dn_hg38.bed", sep="\t", header=None, names=["c", "s", "e", "n"])
dn = dn.reset_index(drop=True).iloc[lifted.n.to_numpy()].assign(chrom=lifted.c.str.replace("chr", "").to_numpy(), pos38=lifted.e.to_numpy())
dn = dn[dn.chrom.isin(AUTOS)]
dn["ref"], dn["alt"] = dn.Variant.str[0], dn.Variant.str[2]
print(f"lifted to hg38 autosomes: {len(dn):,}", flush=True)
# --- genes, exons
g, ex = [], []
with gzip.open(GTF, "rt") as f:
    for l in f:
        if l[0] == "#": continue
        p = l.split("\t", 9)
        if p[2] not in ("gene", "exon"): continue
        c = p[0].replace("chr", "")
        if c not in AUTOS: continue
        if p[2] == "gene":
            gid = p[8].split('gene_id "')[1].split('"')[0].split(".")[0]; g.append((c, int(p[3]) - 1, int(p[4]), p[6], gid))
        else: ex.append((c, int(p[3]) - 1, int(p[4])))
g = pd.DataFrame(g, columns=["chrom", "s", "e", "strand", "gene_id"]); ex = pd.DataFrame(ex, columns=["chrom", "s", "e"])
gt = pd.read_csv(GTEX, sep="\t", skiprows=2, usecols=["Name", "Testis"]); gt["gene_id"] = gt.Name.str.split(".").str[0]
g = g.merge(gt.groupby("gene_id").Testis.max().rename("tpm").reset_index(), on="gene_id", how="left")
g["tb"] = np.where(g.tpm.isna(), "NA", TL[np.searchsorted(TPM, g.tpm.fillna(0).to_numpy(), side="right")])
idx = fai(FA); BASE = {ord(b): i for i, b in enumerate("ACGT")}
cnt_rows, dn_rows = [], []
for ch in AUTOS:
    L = idx["chr" + ch][0]; seq = read_chrom(FA, "chr" + ch, idx)
    cov = np.zeros(L + 1, np.int16); gg = g[g.chrom == ch]
    np.add.at(cov, gg.s.to_numpy(), 1); np.add.at(cov, gg.e.to_numpy(), -1); cov = np.cumsum(cov)[:L]
    exm = np.zeros(L + 1, np.int32); ee = ex[ex.chrom == ch]
    np.add.at(exm, np.clip(ee.s.to_numpy() - 50, 0, L), 1); np.add.at(exm, np.clip(ee.e.to_numpy() + 50, 0, L), -1); exm = np.cumsum(exm)[:L] > 0
    ok = (cov == 1) & ~exm
    gid_at = np.full(L, -1, np.int32)
    for i, r in enumerate(gg.itertuples()):
        seg = slice(r.s, r.e); m = ok[seg]
        gid_at[seg][m] = i
        b = seq[seg][m]; c4 = np.array([(b == ord(x)).sum() for x in "ACGT"])
        cnt_rows.append((r.strand, r.tb, *c4))
    d = dn[dn.chrom == ch]; p0 = d.pos38.to_numpy() - 1
    gi = gid_at[p0]; keep = gi >= 0; d = d[keep]; gi = gi[keep]; p0 = p0[keep]
    refok = seq[p0] == d.ref.map(ord).to_numpy(); d = d[refok]; gi = gi[refok]
    dn_rows.append(d.assign(gstrand=gg.strand.to_numpy()[gi], tb=gg.tb.to_numpy()[gi]))
    print(f"chr{ch}: single-gene deep intronic {ok.sum() / 1e6:.0f} Mb, DNMs {len(d):,}", flush=True)
C = pd.DataFrame(cnt_rows, columns=["gstrand", "tb", "A", "C", "G", "T"]).groupby(["gstrand", "tb"]).sum()
D = pd.concat(dn_rows)
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}
fold = D.ref.isin(["A", "C"]).to_numpy()
D["fref"] = np.where(fold, D.ref, D.ref.map(COMP)); D["falt"] = np.where(fold, D.alt, D.alt.map(COMP))
D["fstrand"] = np.where(fold, "+", "-")
D["txs"] = np.where(D.fstrand == D.gstrand, "coding", "template")
D["change"] = D.fref + ">" + D.falt
rows = []
for chg, grp in D.groupby("change"):
    b = chg[0]; bc = COMP[b]
    for tb in list(TL) + ["all"]:
        x = grp if tb == "all" else grp[grp.tb == tb]
        cc = C if tb == "all" else C[C.index.get_level_values(1) == tb]
        # bases of folded kind b on the coding strand: genes on + with + base b, genes on - with + base comp(b)
        nb_cod = cc.loc[cc.index.get_level_values(0) == "+", b].sum() + cc.loc[cc.index.get_level_values(0) == "-", bc].sum()
        nb_tem = cc.loc[cc.index.get_level_values(0) == "+", bc].sum() + cc.loc[cc.index.get_level_values(0) == "-", b].sum()
        kc, kt = int((x.txs == "coding").sum()), int((x.txs == "template").sum())
        rr = (kt / nb_tem) / (kc / nb_cod) if kc and kt else np.nan
        se = np.sqrt(1 / kc + 1 / kt) if kc and kt else np.nan
        rows.append(dict(change=chg, tpm=tb, dnm_coding=kc, dnm_template=kt, bases_coding=int(nb_cod), bases_template=int(nb_tem),
                         rate_ratio_template_over_coding=rr, lo=rr * np.exp(-1.96 * se), hi=rr * np.exp(1.96 * se)))
R = pd.DataFrame(rows); R.to_csv(f"{out}/denovo_strand.tsv", sep="\t", index=False, float_format="%.4g")
pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))
