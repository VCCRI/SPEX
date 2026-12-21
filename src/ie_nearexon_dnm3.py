#!/usr/bin/env python3
"""De novo CpG transition rate per CpG position by exon-distance bin, WITHIN strata of gnomAD methylation BED level
(score 0 L, 1-5 M, >= 6 H, missing) x UCSC CpG island, by de novo source: denovo-db v1.6.1 non-SSC genomes and SSC genomes
(Turner 2017 / Werling 2018 / Turner 2016), their union, and per study (Jonsson2017 (deCODE), Yuen2017 (MSSNG), other non-SSC, SSC).
Both sets lifted hg19 -> hg38 here (same liftOver + chain as ie_denovo.py). Output columns per source: nonssc, ssc, all.
Bins and gene types as ie_nearexon.py. Output check1b_dnm_cpg_strata.tsv; ratio vs protein-coding intron > 5000 within each stratum,
Poisson log-normal CI; plus a composition-standardised ratio per bin (stratum rates weighted by the pc intron > 5000 site mix).
  ie_nearexon_dnm.py <out>"""
import gzip, os, sys, time, numpy as np, pandas as pd
H = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact"; sys.path.insert(0, H)
from ie_common import *  # noqa
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
GTF = "/g/data/jb96/steve/spliceai_patch/reference_files2/gencode.v49.annotation.gtf.gz"; DND = f"{H}/run/full/denovo"
BINS = ["CDS", "3'UTR", "other pc exon", "lncRNA exon", "other exon", "intron 1-50", "intron 51-200", "intron 201-1000", "intron 1001-5000",
        "intron >5000", "intergenic"]
GT = ["pc", "lnc", "other", "none"]; ML = ["L", "M", "H", "missing"]
Z = np.load(f"{DATA}/intervals.npz")
genes, exons, tx = [], [], {}
with gzip.open(GTF, "rt") as f:
    for l in f:
        if l[0] == "#": continue
        p = l.split("\t", 9); c = p[0].replace("chr", "")
        if c not in AUTOS: continue
        if p[2] == "gene": genes.append((c, int(p[3]) - 1, int(p[4]), p[8].split('gene_type "')[1].split('"')[0]))
        elif p[2] == "exon": exons.append((c, int(p[3]) - 1, int(p[4]), p[8].split('gene_type "')[1].split('"')[0]))
        if p[2] in ("CDS", "UTR", "stop_codon") and 'transcript_type "protein_coding"' in p[8]:
            t = p[8].split('transcript_id "')[1].split('"')[0]
            tx.setdefault(t, [c, p[6], [], [], []])[{"CDS": 2, "UTR": 3, "stop_codon": 4}[p[2]]].append((int(p[3]) - 1, int(p[4])))
genes = pd.DataFrame(genes, columns=["c", "s", "e", "gtype"]); exons = pd.DataFrame(exons, columns=["c", "s", "e", "gtype"])
cds, u3 = [], []
for t, (c, s, cd, ut, sc) in tx.items():
    cds += [(c, a, b) for a, b in cd + sc]
    if not cd: continue
    lo, hi = min(a for a, _ in cd), max(b for _, b in cd)
    u3 += [(c, a, b) for a, b in ut if (s == "+" and a >= hi) or (s == "-" and b <= lo)]
cds = pd.DataFrame(cds, columns=["c", "s", "e"]); u3 = pd.DataFrame(u3, columns=["c", "s", "e"])
import subprocess
LO = "/g/data/jb96/steve/envs/savvi_rbp/bin/liftOver"; CHAIN = f"{DATA}/hg19ToHg38.over.chain.gz"
def load_dn(path, tag):
    with gzip.open(path, "rt") as f: nskip = next(i for i, l in enumerate(f) if not l.startswith("##"))
    d = pd.read_csv(path, sep="\t", skiprows=nskip, low_memory=False).rename(columns=lambda c: c.lstrip("#"))
    d = d[(d.SequenceType == "genome") & d.Variant.str.match(r"^[ACGT]>[ACGT]$")].drop_duplicates(["SampleID", "Chr", "Position", "Variant"])
    d = d[d.Chr.astype(str).isin(AUTOS)].reset_index(drop=True)
    bed = f"{out}/{tag}_hg19.bed"
    pd.DataFrame(dict(c="chr" + d.Chr.astype(str), s=d.Position - 1, e=d.Position, n=np.arange(len(d)))).to_csv(bed, sep="\t", header=False, index=False)
    subprocess.run([LO, bed, CHAIN, f"{out}/{tag}_hg38.bed", f"{out}/{tag}_unmapped.bed"], check=True)
    lf = pd.read_csv(f"{out}/{tag}_hg38.bed", sep="\t", header=None, names=["c", "s", "e", "n"])
    d = d.iloc[lf.n.to_numpy()].assign(chrom=lf.c.str.replace("chr", "").to_numpy(), pos38=lf.e.to_numpy())
    d = d[d.chrom.isin(AUTOS)].copy(); d["ref"], d["alt"] = d.Variant.str[0], d.Variant.str[2]; d["src"] = tag
    print(f"{tag}: {len(d):,} genome SNV DNMs on hg38 autosomes, {d.SampleID.nunique():,} samples", flush=True)
    return d
dn = pd.concat([load_dn(f"{DATA}/denovo-db.non-ssc.tsv.gz", "nonssc"), load_dn(f"{DATA}/dl_ssc/denovo-db.ssc-samples.variants.tsv.gz", "ssc")],
               ignore_index=True)
dn["src"] = np.where(dn.src == "ssc", "SSC", np.where(dn.StudyName.isin(["Jonsson2017", "Yuen2017"]), dn.StudyName, "other_nonssc"))
SRCS = ["Jonsson2017", "Yuen2017", "other_nonssc", "SSC"]
mb = pd.read_csv(f"{DATA}/methylation.bed", sep="\t", header=None, usecols=[0, 1, 3], names=["c", "s", "score"], dtype={"c": str})
mb["c"] = mb.c.str.replace("chr", ""); mb["lv"] = np.where(mb.score == 0, 0, np.where(mb.score <= 5, 1, 2)).astype(np.int8)
idx = fai(FA); NS = len(BINS) * 4 * 4 * 2; site = np.zeros(NS, np.int64); dnmS = {t: np.zeros(NS, np.int64) for t in SRCS}
for ch in AUTOS:
    t0 = time.time(); L = idx["chr" + ch][0]; seq = read_chrom(FA, "chr" + ch, idx)
    def cover(df):
        a = np.zeros(L + 1, np.int32); np.add.at(a, df.s.to_numpy(), 1); np.add.at(a, df.e.to_numpy(), -1); return np.cumsum(a)[:L] > 0
    gg = genes[genes.c == ch]; ee = exons[exons.c == ch]
    ingene = cover(gg); pcg = cover(gg[gg.gtype == "protein_coding"]); lncg = cover(gg[gg.gtype == "lncRNA"])
    exany = cover(ee); expc = cover(ee[ee.gtype == "protein_coding"]); exlnc = cover(ee[ee.gtype == "lncRNA"])
    isc = cover(cds[cds.c == ch]); is3 = cover(u3[u3.c == ch])
    gtc = np.full(L, 3, np.int8); gtc[ingene] = 2; gtc[lncg] = 1; gtc[pcg] = 0
    ar = np.arange(L, dtype=np.int64)
    left = np.maximum.accumulate(np.where(exany, ar, -10 ** 12)); right = np.minimum.accumulate(np.where(exany, ar, 10 ** 12)[::-1])[::-1]
    dist = np.minimum(ar - left, right - ar); del left, right, ar
    b = np.full(L, 10, np.int8); ib = np.searchsorted([50, 200, 1000, 5000], dist, side="left") + 5
    b[ingene] = ib[ingene]; del ib, dist
    b[exany] = 4; b[exlnc] = 3; b[expc] = 2; b[is3] = 1; b[isc] = 0
    nxt = np.empty(L, np.uint8); nxt[:-1] = seq[1:]; nxt[-1] = ord("N"); prv = np.empty(L, np.uint8); prv[1:] = seq[:-1]; prv[0] = ord("N")
    cpg = ((seq == ord("C")) & (nxt == ord("G"))) | ((seq == ord("G")) & (prv == ord("C")))
    ml = np.full(L, 3, np.int8); m = mb[mb.c == ch]; ml[m.s.to_numpy()] = m.lv.to_numpy()       # BED keyed by 0-based position (as ie_final)
    isl = np.zeros(L, bool)
    if f"island|{ch}|s" in Z.files:
        st, en = Z[f"island|{ch}|s"], Z[f"island|{ch}|e"]; a = np.zeros(L + 1, np.int32); np.add.at(a, st, 1); np.add.at(a, np.minimum(en, L), -1); isl = np.cumsum(a)[:L] > 0
    bad = np.zeros(L, bool)
    for k in ("lcr", "gapc"):
        if f"{k}|{ch}|s" in Z.files:
            st, en = Z[f"{k}|{ch}|s"], Z[f"{k}|{ch}|e"]; a = np.zeros(L + 1, np.int32); np.add.at(a, st, 1); np.add.at(a, np.minimum(en, L), -1); bad |= np.cumsum(a)[:L] > 0
    code = ((b.astype(np.int64) * 4 + gtc) * 4 + ml) * 2 + isl
    keep = cpg & ~bad
    site += np.bincount(code[keep], minlength=NS)
    d0 = dn[dn.chrom == ch]; q = d0.pos38.to_numpy() - 1
    r_, a_ = d0.ref.to_numpy(), d0.alt.to_numpy()
    ti = ((r_ == "C") & (a_ == "T")) | ((r_ == "G") & (a_ == "A"))
    k = (seq[q] == d0.ref.map(ord).to_numpy()) & ti & keep[q]
    for t in SRCS: dnmS[t] += np.bincount(code[q[k & (d0.src == t).to_numpy()]], minlength=NS)
    print(f"chr{ch}: CpG sites {keep.sum():,}, CpG ti DNMs {k.sum():,}; methylation BED missing at {(ml[keep] == 3).mean():.3f} of CpG; {time.time() - t0:.0f} s", flush=True)
ii = np.arange(NS); allT = []; 
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
for src in SRCS:
    dnm = dnmS[src]
    T = pd.DataFrame(dict(bin=np.array(BINS)[ii // 32], gtype=np.array(GT)[(ii // 8) % 4], meth=np.array(ML)[(ii // 2) % 4], island=ii % 2 == 1, sites=site, dnm=dnm))
    T = T[T.sites > 0]; T["rate"] = T.dnm / T.sites
    ref = T[(T.bin == "intron >5000") & (T.gtype == "pc")].set_index(["meth", "island"])
    T = T.join(ref[["rate", "dnm", "sites"]].rename(columns=lambda c: "ref_" + c), on=["meth", "island"])
    T["ratio"] = np.where(T.ref_dnm > 0, T.rate / T.ref_rate, np.nan)
    se = np.sqrt(1 / T.dnm + 1 / T.ref_dnm); T["lo"] = T.ratio * np.exp(-1.96 * se); T["hi"] = T.ratio * np.exp(1.96 * se)
    allT.append(T.assign(src=src))
    x = T[(T.meth == "H") & ~T.island & T.gtype.isin(["pc", "lnc", "none"])]
    print(f"\n[{src}] CpG ti DNM rate ratio, high BED non-island, vs pc intron > 5000:")
    print(x[["gtype", "bin", "dnm", "sites", "ratio", "lo", "hi"]].round(3).to_string(index=False), flush=True)
T = pd.concat(allT); T.to_csv(f"{out}/check1d_dnm_cpg_strata_by_study.tsv", sep="\t", index=False, float_format="%.5g")
