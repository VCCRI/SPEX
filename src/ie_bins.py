"""Per-position annotation arrays shared by the near-exon / transcription analyses. Same definitions as ie_nearexon.py:
  bin    0 CDS (pc CDS + stop codon), 1 3' UTR (pc transcripts, beyond the CDS end), 2 other pc exon, 3 lncRNA exon, 4 other exon,
         intronic (inside a gene body, not exonic) by distance to the nearest exon of any gene: 5 1-50, 6 51-200, 7 201-1000,
         8 1001-5000, 9 > 5000; 10 intergenic (no gene body)
  gtc    0 pc gene body, 1 lncRNA gene body only, 2 other gene type, 3 none
  gstr   +1 / -1 strand of the single GENCODE v49 gene covering the position (any type); 0 if none or >= 2 genes
  tpmb   GTEx v8 median testis TPM bin of that single gene: 0 < 1, 1 1-10, 2 10-50, 3 >= 50; -1 if no single gene or no GTEx row
  ml     gnomAD methylation BED level at the position: 0 L (score 0), 1 M (1-5), 2 H (>= 6), 3 missing
  isl    UCSC CpG island; bad = LCR or gap/centromere (data/intervals.npz)"""
import gzip, numpy as np, pandas as pd
from ie_common import AUTOS, DATA
GTF = "/g/data/jb96/steve/spliceai_patch/reference_files2/gencode.v49.annotation.gtf.gz"
GTEX = "/g/data/jb96/References_and_Databases/gtex/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
BINS = ["CDS", "3'UTR", "other pc exon", "lncRNA exon", "other exon", "intron 1-50", "intron 51-200", "intron 201-1000", "intron 1001-5000",
        "intron >5000", "intergenic"]
GT = ["pc", "lnc", "other", "none"]; TPMB = ["<1", "1-10", "10-50", ">=50"]; ML = ["L", "M", "H", "missing"]

def load_tables(chroms=AUTOS):
    genes, exons, tx = [], [], {}
    with gzip.open(GTF, "rt") as f:
        for l in f:
            if l[0] == "#": continue
            p = l.split("\t", 9); c = p[0].replace("chr", "")
            if c not in chroms: continue
            if p[2] == "gene":
                genes.append((c, int(p[3]) - 1, int(p[4]), p[6], p[8].split('gene_type "')[1].split('"')[0], p[8].split('gene_id "')[1].split('"')[0].split(".")[0]))
            elif p[2] == "exon": exons.append((c, int(p[3]) - 1, int(p[4]), p[8].split('gene_type "')[1].split('"')[0]))
            if p[2] in ("CDS", "UTR", "stop_codon") and 'transcript_type "protein_coding"' in p[8]:
                t = p[8].split('transcript_id "')[1].split('"')[0]
                tx.setdefault(t, [c, p[6], [], [], []])[{"CDS": 2, "UTR": 3, "stop_codon": 4}[p[2]]].append((int(p[3]) - 1, int(p[4])))
    genes = pd.DataFrame(genes, columns=["c", "s", "e", "strand", "gtype", "gene_id"]); exons = pd.DataFrame(exons, columns=["c", "s", "e", "gtype"])
    gt = pd.read_csv(GTEX, sep="\t", skiprows=2, usecols=["Name", "Testis"]); gt["gene_id"] = gt.Name.str.split(".").str[0]
    genes = genes.merge(gt.groupby("gene_id").Testis.max().rename("tpm").reset_index(), on="gene_id", how="left")
    genes["tpmb"] = np.where(genes.tpm.isna(), -1, np.searchsorted([1, 10, 50], genes.tpm.fillna(0).to_numpy(), side="right")).astype(np.int8)
    cds, u3 = [], []
    for t, (c, s, cd, ut, sc) in tx.items():                # GENCODE UTR features include the stop codon: CDS extremes from CDS only
        cds += [(c, a, b) for a, b in cd + sc]
        if not cd: continue
        lo, hi = min(a for a, _ in cd), max(b for _, b in cd)
        u3 += [(c, a, b) for a, b in ut if (s == "+" and a >= hi) or (s == "-" and b <= lo)]
    return dict(genes=genes, exons=exons, cds=pd.DataFrame(cds, columns=["c", "s", "e"]), u3=pd.DataFrame(u3, columns=["c", "s", "e"]),
                Z=np.load(f"{DATA}/intervals.npz"))

_MB = None
def _mbed():
    global _MB
    if _MB is None:
        m = pd.read_csv(f"{DATA}/methylation.bed", sep="\t", header=None, usecols=[0, 1, 3], names=["c", "s", "score"], dtype={"c": str})
        m["c"] = m.c.str.replace("chr", ""); m["lv"] = np.where(m.score == 0, 0, np.where(m.score <= 5, 1, 2)).astype(np.int8); _MB = m
    return _MB

def arrays(ch, L, Tb, meth=True):
    def cover(df):
        a = np.zeros(L + 1, np.int32); np.add.at(a, np.minimum(df.s.to_numpy(), L), 1); np.add.at(a, np.minimum(df.e.to_numpy(), L), -1)
        return np.cumsum(a)[:L]
    G = Tb["genes"]; gg = G[G.c == ch]; E = Tb["exons"]; ee = E[E.c == ch]
    ncov = cover(gg); ingene = ncov > 0
    pcg = cover(gg[gg.gtype == "protein_coding"]) > 0; lncg = cover(gg[gg.gtype == "lncRNA"]) > 0
    exany = cover(ee) > 0; expc = cover(ee[ee.gtype == "protein_coding"]) > 0; exlnc = cover(ee[ee.gtype == "lncRNA"]) > 0
    C = Tb["cds"]; U = Tb["u3"]; isc = cover(C[C.c == ch]) > 0; is3 = cover(U[U.c == ch]) > 0
    gtc = np.full(L, 3, np.int8); gtc[ingene] = 2; gtc[lncg] = 1; gtc[pcg] = 0
    ar = np.arange(L, dtype=np.int64)
    left = np.maximum.accumulate(np.where(exany, ar, -10 ** 12)); right = np.minimum.accumulate(np.where(exany, ar, 10 ** 12)[::-1])[::-1]
    dist = np.minimum(ar - left, right - ar); del left, right, ar
    b = np.full(L, 10, np.int8); ib = np.searchsorted([50, 200, 1000, 5000], dist, side="left") + 5
    b[ingene] = ib[ingene]; del ib, dist
    b[exany] = 4; b[exlnc] = 3; b[expc] = 2; b[is3] = 1; b[isc] = 0
    one = ncov == 1; gstr = np.zeros(L, np.int8); tpmb = np.full(L, -1, np.int8)
    for r in gg.itertuples():
        sl = slice(r.s, r.e); m = one[sl]
        gstr[sl][m] = 1 if r.strand == "+" else -1; tpmb[sl][m] = r.tpmb
    Z = Tb["Z"]; isl = np.zeros(L, bool); bad = np.zeros(L, bool)
    for k in ("island", "lcr", "gapc"):
        if f"{k}|{ch}|s" in Z.files:
            st, en = Z[f"{k}|{ch}|s"], Z[f"{k}|{ch}|e"]; a = np.zeros(L + 1, np.int32); np.add.at(a, np.minimum(st, L), 1); np.add.at(a, np.minimum(en, L), -1)
            v = np.cumsum(a)[:L] > 0
            if k == "island": isl = v
            else: bad |= v
    out = dict(b=b, gtc=gtc, gstr=gstr, tpmb=tpmb, isl=isl, bad=bad)
    if meth:
        m = _mbed(); m = m[m.c == ch]; ml = np.full(L, 3, np.int8); ml[m.s.to_numpy()] = m.lv.to_numpy(); out["ml"] = ml
    return out

def load_dnm(path, out, tag):
    """denovo-db genome SNV DNMs, hg19 -> hg38 (same selection and liftOver as ie_denovo.py)"""
    import subprocess, os
    LO = "/g/data/jb96/steve/envs/savvi_rbp/bin/liftOver"; CHAIN = f"{DATA}/hg19ToHg38.over.chain.gz"
    with gzip.open(path, "rt") as f: nskip = next(i for i, l in enumerate(f) if not l.startswith("##"))
    d = pd.read_csv(path, sep="\t", skiprows=nskip, low_memory=False).rename(columns=lambda c: c.lstrip("#"))
    d = d[(d.SequenceType == "genome") & d.Variant.str.match(r"^[ACGT]>[ACGT]$")].drop_duplicates(["SampleID", "Chr", "Position", "Variant"])
    d = d[d.Chr.astype(str).isin(AUTOS)].reset_index(drop=True)
    bed = f"{out}/{tag}_hg19.bed"; os.makedirs(out, exist_ok=True)
    pd.DataFrame(dict(c="chr" + d.Chr.astype(str), s=d.Position - 1, e=d.Position, n=np.arange(len(d)))).to_csv(bed, sep="\t", header=False, index=False)
    subprocess.run([LO, bed, CHAIN, f"{out}/{tag}_hg38.bed", f"{out}/{tag}_unmapped.bed"], check=True)
    lf = pd.read_csv(f"{out}/{tag}_hg38.bed", sep="\t", header=None, names=["c", "s", "e", "n"])
    d = d.iloc[lf.n.to_numpy()].assign(chrom=lf.c.str.replace("chr", "").to_numpy(), pos38=lf.e.to_numpy())
    d = d[d.chrom.isin(AUTOS)].copy(); d["ref"], d["alt"] = d.Variant.str[0], d.Variant.str[2]
    return d
