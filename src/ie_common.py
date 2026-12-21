"""Shared paths and helpers for the iMAPS-style pipeline (Findlay 2024 iMAPS model on gnomAD v4.1 genomes)."""
import gzip, os, numpy as np, pandas as pd
CX = "/g/data/jb96/steve/CAPS_extensions_2026"; B = f"{CX}/benchmark"; H = f"{CX}/imaps_exact"; DATA = f"{H}/data"
FA = "/g/data/jb96/References_and_Databases/Homo_sapiens_assembly38.fasta/Homo_sapiens_assembly38.fasta"
SRC = f"{B}/work/gnomad41_shap_gw.parquet"; STRATA = f"{CX}/strand_phat/work/strata.parquet"
AUTOS = [str(c) for c in range(1, 23)]
FLANK = 5                                    # hexanucleotide = 5 bases each side (Findlay: k = 11)
COMP = bytes.maketrans(b"ACGTN", b"TGCAN")
def fai(path):
    d = {}
    for l in open(path + ".fai"):
        n, ln, off, lb, lw = l.split("\t")[:5]; d[n] = (int(ln), int(off), int(lb), int(lw))
    return d
def read_chrom(path, name, idx=None):
    """whole chromosome as uppercase uint8 array (0-based)"""
    idx = idx or fai(path); ln, off, lb, lw = idx[name]
    nlines = (ln + lb - 1) // lb; nbytes = ln + nlines * (lw - lb)
    with open(path, "rb") as f:
        f.seek(off); raw = f.read(nbytes)
    a = np.frombuffer(raw, dtype=np.uint8); a = a[(a != 10) & (a != 13)][:ln]
    assert len(a) == ln, (name, len(a), ln)
    return (a & 0xDF).astype(np.uint8)   # ASCII upper case (a-z -> A-Z; A, C, G, T, N unchanged)
def merge(st, en):
    o = np.argsort(st, kind="stable"); st, en = st[o], en[o]
    if len(st) == 0: return st, en
    ms, me = [st[0]], [en[0]]
    for s, e in zip(st[1:], en[1:]):
        if s <= me[-1]: me[-1] = max(me[-1], e)
        else: ms.append(s); me.append(e)
    return np.array(ms, np.int64), np.array(me, np.int64)
def inside(pos0, st, en):
    """pos0: 0-based positions; st/en merged half-open intervals -> bool"""
    i = np.searchsorted(st, pos0, side="right") - 1
    ok = i >= 0
    out = np.zeros(len(pos0), bool); out[ok] = pos0[ok] < en[i[ok]]
    return out
def load_bed(path, chrom_col=0, start_col=1, end_col=2, skip_prefix="#", strip_chr=True):
    op = gzip.open if path.endswith(".gz") else open
    rows = []
    with op(path, "rt") as f:
        for l in f:
            if l.startswith(skip_prefix) or l.startswith("track") or l.startswith("browser"): continue
            p = l.rstrip("\n").split("\t"); c = p[chrom_col]
            if strip_chr and c.startswith("chr"): c = c[3:]
            rows.append((c, int(p[start_col]), int(p[end_col])))
    d = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    return {c: merge(g.start.to_numpy(np.int64), g.end.to_numpy(np.int64)) for c, g in d.groupby("chrom")}
