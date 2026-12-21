#!/usr/bin/env python3
"""De novo mutations by change x transcription strand in single-gene deep introns (> 50 bp from any GENCODE v49 exon, as ie_denovo.py)
and single-gene 3' UTRs (GENCODE v49 protein-coding transcripts: UTR segments beyond the CDS end, minus any CDS), with base counts (rate),
for the template / coding rate ratio of Fig. 2a. tx_strand = strand of the FOLDED ref base (A/C): 'coding' = the labelled change on the
coding (sense) strand, 'template' = on the template strand. De novo: denovo-db v1.6.1 non-SSC genome DNMs (lifted set from ie_denovo.py).
Output dnm_strand.tsv.
  ie_phatstrand.py <denovo dir> <outdir>"""
import gzip, os, sys, numpy as np, pandas as pd
H = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact"; sys.path.insert(0, H)
from ie_common import *  # noqa
dnd, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
CH = ["A>C", "A>G", "A>T", "C>A", "C>G", "C>T non-CpG", "C>T CpG"]
GTF = "/g/data/jb96/steve/spliceai_patch/reference_files2/gencode.v49.annotation.gtf.gz"

# --- de novo mutations by change x strand in single-gene DI (> 50 bp from any v49 exon, as ie_denovo.py) and 3' UTR (protein-coding transcripts)
with gzip.open(f"{DATA}/denovo-db.non-ssc.tsv.gz", "rt") as f: nskip = next(i for i, l in enumerate(f) if not l.startswith("##"))
dn = pd.read_csv(f"{DATA}/denovo-db.non-ssc.tsv.gz", sep="\t", skiprows=nskip, low_memory=False).rename(columns=lambda c: c.lstrip("#"))
dn = dn[(dn.SequenceType == "genome") & dn.Variant.str.match(r"^[ACGT]>[ACGT]$")].drop_duplicates(["SampleID", "Chr", "Position", "Variant"])
dn = dn[dn.Chr.astype(str).isin(AUTOS)].reset_index(drop=True)      # identical selection to ie_denovo.py, so the bed name = row index
h19 = pd.read_csv(f"{dnd}/dn_hg19.bed", sep="\t", header=None, names=["c", "s", "e", "n"])
assert len(h19) == len(dn) and (h19.s.to_numpy() == dn.Position.to_numpy() - 1).all(), "dn_hg19.bed does not match this denovo-db selection"
lifted = pd.read_csv(f"{dnd}/dn_hg38.bed", sep="\t", header=None, names=["c", "s", "e", "n"])
dn = dn.iloc[lifted.n.to_numpy()].assign(chrom=lifted.c.str.replace("chr", "").to_numpy(), pos38=lifted.e.to_numpy())
dn = dn[dn.chrom.isin(AUTOS)]; dn["ref"], dn["alt"] = dn.Variant.str[0], dn.Variant.str[2]
genes, exons, tx = [], [], {}
with gzip.open(GTF, "rt") as f:
    for l in f:
        if l[0] == "#": continue
        p = l.split("\t", 9); c = p[0].replace("chr", "")
        if c not in AUTOS: continue
        if p[2] == "gene": genes.append((c, int(p[3]) - 1, int(p[4]), p[6]))
        elif p[2] == "exon": exons.append((c, int(p[3]) - 1, int(p[4])))
        if p[2] in ("CDS", "UTR", "stop_codon") and 'transcript_type "protein_coding"' in p[8]:
            t = p[8].split('transcript_id "')[1].split('"')[0]
            tx.setdefault(t, [c, p[6], [], [], []])[{"CDS": 2, "UTR": 3, "stop_codon": 4}[p[2]]].append((int(p[3]) - 1, int(p[4])))
genes = pd.DataFrame(genes, columns=["chrom", "s", "e", "strand"]); exons = pd.DataFrame(exons, columns=["chrom", "s", "e"])
u3, cds = [], []
for t, (c, s, cd, ut, sc) in tx.items():                            # GENCODE UTR features include the stop codon, so extremes = CDS only
    cds += [(c, a, b) for a, b in cd + sc]                              # stop codons are excluded from the 3' UTR mask via cds
    if not cd: continue
    lo, hi = min(a for a, _ in cd), max(b for _, b in cd)
    u3 += [(c, a, b, s) for a, b in ut if (s == "+" and a >= hi) or (s == "-" and b <= lo)]
u3 = pd.DataFrame(u3, columns=["chrom", "s", "e", "strand"]); cds = pd.DataFrame(cds, columns=["chrom", "s", "e"])
idx = fai(FA); BASE = "ACGT"; CMP = {"A": "T", "C": "G", "G": "C", "T": "A"}
cnt = {r: {} for r in ("DI", "UTR3")}; dl = {r: [] for r in ("DI", "UTR3")}; nref = [0, 0]
for ch in AUTOS:
    L = idx["chr" + ch][0]; seq = read_chrom(FA, "chr" + ch, idx)
    def cover(df, pad=0):
        a = np.zeros(L + 1, np.int32); np.add.at(a, np.clip(df.s.to_numpy() - pad, 0, L), 1); np.add.at(a, np.clip(df.e.to_numpy() + pad, 0, L), -1)
        return np.cumsum(a)[:L]
    gg = genes[genes.chrom == ch]; one = cover(gg) == 1; gplus = cover(gg[gg.strand == "+"]) > 0
    uu = u3[u3.chrom == ch]; plus = cover(uu[uu.strand == "+"]) > 0; minus = cover(uu[uu.strand == "-"]) > 0
    masks = {"DI": (one & ~(cover(exons[exons.chrom == ch], 50) > 0), np.where(gplus, "+", "-")),
             "UTR3": (one & (plus ^ minus) & ~(cover(cds[cds.chrom == ch]) > 0), np.where(plus, "+", "-"))}
    nxt = np.empty(L, np.uint8); nxt[:-1] = seq[1:]; nxt[-1] = ord("N"); prv = np.empty(L, np.uint8); prv[1:] = seq[:-1]; prv[0] = ord("N")
    cpgpos = ((seq == ord("C")) & (nxt == ord("G"))) | ((seq == ord("G")) & (prv == ord("C")))
    d0 = dn[dn.chrom == ch]; q0 = d0.pos38.to_numpy() - 1; rk = seq[q0] == d0.ref.map(ord).to_numpy()
    nref[0] += int(rk.sum()); nref[1] += len(d0)
    for reg, (ok, gs) in masks.items():
        c_ = cnt[reg]
        for strand in "+-":
            m = ok & (gs == strand)
            for b in BASE: c_[(strand, b)] = c_.get((strand, b), 0) + int((m & (seq == ord(b))).sum())
            c_[(strand, "CpG")] = c_.get((strand, "CpG"), 0) + int((m & cpgpos).sum())
        k = rk & ok[q0]; d = d0[k]; p0 = q0[k]
        dl[reg].append(d.assign(gstrand=gs[p0], cpg=cpgpos[p0]))
    print(f"chr{ch}: DI {masks['DI'][0].sum() / 1e6:.0f} Mb, UTR3 {masks['UTR3'][0].sum() / 1e6:.1f} Mb", flush=True)
print(f"DNM ref match on hg38: {nref[0]:,} / {nref[1]:,}", flush=True)
ur = []
for reg in ("DI", "UTR3"):
    Dn = pd.concat(dl[reg]); fold = Dn.ref.isin(["A", "C"]).to_numpy(); c_ = cnt[reg]
    Dn["fref"] = np.where(fold, Dn.ref, Dn.ref.map(CMP)); Dn["falt"] = np.where(fold, Dn.alt, Dn.alt.map(CMP))
    Dn["txs"] = np.where(np.where(fold, "+", "-") == Dn.gstrand, "coding", "template")
    Dn["change"] = np.where(Dn.fref + Dn.falt == "CT", np.where(Dn.cpg, "C>T CpG", "C>T non-CpG"), Dn.fref + ">" + Dn.falt)
    ncpg_c = (c_[("+", "CpG")] + c_[("-", "CpG")]) // 2              # CpG counted at C and G: sites = count / 2 = CpG C per strand
    for chg_ in CH:
        b = chg_[0]; bc = CMP[b]
        nb_cod = c_[("+", b)] + c_[("-", bc)]; nb_tem = c_[("+", bc)] + c_[("-", b)]
        if chg_ == "C>T CpG": nb_cod = nb_tem = ncpg_c
        elif chg_ == "C>T non-CpG": nb_cod, nb_tem = nb_cod - ncpg_c, nb_tem - ncpg_c
        x = Dn[Dn.change == chg_]; kc, kt = int((x.txs == "coding").sum()), int((x.txs == "template").sum())
        rr = (kt / nb_tem) / (kc / nb_cod) if kc and kt else np.nan; se = np.sqrt(1 / kc + 1 / kt) if kc and kt else np.nan
        ur.append(dict(region=reg, change=chg_, dnm_coding=kc, dnm_template=kt, bases_coding=nb_cod, bases_template=nb_tem,
                       rate_ratio_template_over_coding=rr, lo=rr * np.exp(-1.96 * se), hi=rr * np.exp(1.96 * se)))
U = pd.DataFrame(ur); U.to_csv(f"{out}/dnm_strand.tsv", sep="\t", index=False, float_format="%.4g")
print("\nDNMs in single-gene DI and 3' UTR (DI should match denovo_strand.tsv 'all' for non-C>T changes)\n" + U.round(3).to_string(index=False), flush=True)
