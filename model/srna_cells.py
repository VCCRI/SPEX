"""Small RNA gene cells for the V1ss small RNA offset: 0 none, 1 tRNA body, 2 tRNA flank 1-100 bp, 3 snRNA/Pol III body,
4 snRNA/Pol III flank. T = GtRNAdb hg38 high-confidence tRNAs (chr1-22), S = 41 named snRNA / Pol III genes (GENCODE v49,
data/smallrna/pol3_snrna_genes_gencode49.tsv). Both tables 1-based inclusive, as pos. Body before flank, then tRNA before snRNA."""
import os

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
TRNA = "/g/data/jb96/steve/CAPS_extensions_2026/verifier/data/trna/hg38-tRNAs-confidence-set.out"
SRNA = os.path.join(D, "data/smallrna/pol3_snrna_genes_gencode49.tsv")


def loci(c):
    t, s = [], []
    for line in open(TRNA).readlines()[3:]:
        f = [x.strip() for x in line.split("\t")]
        if f[0] == c:
            a, b = int(f[2]), int(f[3])
            t.append((min(a, b), max(a, b)))
    for line in open(SRNA):
        f = line.split("\t")
        if f[0] == c:
            s.append((int(f[1]), int(f[2])))
    return t, s


def inside(p, iv):
    if not iv:
        return np.zeros(len(p), bool)
    iv = sorted(iv)
    st = np.array([a for a, _ in iv])
    en = np.maximum.accumulate(np.array([b for _, b in iv]))
    i = np.searchsorted(st, p, side="right") - 1
    return (i >= 0) & (p <= en[np.maximum(i, 0)])


def cells(c, p):
    t, s = loci(c)
    fl = lambda iv: [x for a, b in iv for x in ((a - 100, a - 1), (b + 1, b + 100))]
    return np.select([inside(p, t), inside(p, s), inside(p, fl(t)), inside(p, fl(s))], [1, 3, 2, 4], 0).astype(np.int8)
