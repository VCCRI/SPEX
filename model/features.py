#!/usr/bin/env python3
"""Feature coding for one chromosome's possible-site table.

Input  work/sites/chr{N}.parquet (build_sites.py), data/tracks/regional_10kb.parquet, work/sites/chr{N}.gc1mb.parquet,
       Roadmap E062 H3K9me3 (hg38 BED) and ENCODE DNase clusters (hg38) from imaps_exact/data (data files only).
Run `features.py --gc-edges` once after all 22 site builds (GC decile edges shared by all chromosomes).
Processes the site table in row slices (memory bounded); positions are 1-based, bins use (pos - 1).
Output work/feat/chr{N}.parquet: all rows, integer feature codes (int16), plus
       work/feat/sample_chr{N}.parquet: uniform 2% sample of N1 rows (seed fixed per chromosome) for fitting.
Codes (sub6 = substitution class on the folded strand: 0 C>A, 1 C>G, 2 C>T, 3 T>A, 4 T>C, 5 T>G):
  ctx7 0..24575, ctx5 0..1535, ctx3 0..95 (hierarchical context, layer A)
  methx: CpG sites: min(meth,16) * 3 + cpg alt (0 C>A, 1 C>G, 2 C>T) -> 0..50 (meth 16 = no score); non-CpG -> 51
  cgi6:  cgi * 12 + cpg * 6 + sub6 -> 0..23
  rt6, rec6, gc6, bval6: decile (0..9; 10 = missing) * 6 + sub6 -> 0..65  (deciles over 10-kb bins / 1-Mb blocks)
  h3k9 6, dnase6: flag * 6 + sub6 -> 0..11
  telo6: distance to the nearer chromosome end (< 1, 1-5, 5-10, >= 10 Mb) * 6 + sub6 -> 0..23
  mcg6: chr8:0-20 Mb flag (maternal C>G cluster region, Jonsson 2017) * 6 + sub6 -> 0..11
  tss6: tss bin (0..4) * 6 + sub6 -> 0..29; te6: te code (0..7) * 6 + sub6 -> 0..47; g4_6, zdna6, simple6: flag * 6 + sub6
  layer B: bval (0..10), rec (0..10), ws_rec: ws class (0 W>S, 1 S>W, 2 other) * 11 + rec -> 0..32,
           covb (median depth < 20, 20-24, 25-29, 30-34, 35-39, >= 40 -> 0..5), cov10b (80-84, 85-89, 90-94, 95-100 -> 0..3),
           tech: umap (0..2) * 8 + segdup * 4 + lcr * 2 + simple -> 0..23, nbr (neighbour SNV flag 0/1)
  theta class tcls: 0 CpG transition, 1 other transition, 2 transversion
  fold = chrom % 2; block = chrom * 1000 + Mb (blockix: same, int16, as a feature); blk10 = block % 10 (arbitrary strata,
  negative control); wb = within-block half (10-kb bin parity) for the block-effect extra
  n1, n1s, n2 (N2: synonymous observed sites, csq == 1), outcome, dnm, csq
"""
import argparse
import json
import os

import numpy as np
import polars as pl
import pyarrow.parquet as pq

D = os.path.dirname(os.path.abspath(__file__))
IE = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/data"
H3K9 = os.path.join(IE, "E062-H3K9me3.hg38.bed")
DNASE = os.path.join(D, "data", "dl", "wgEncodeRegDnaseClustered.hg38.txt.gz")  # UCSC hg38; identical to the imaps_exact copy
FAI = "/g/data/jb96/References_and_Databases/Homo_sapiens_assembly38.fasta/Homo_sapiens_assembly38.fasta.fai"
SAMPLE_RATE = 0.02
GC_EDGES = os.path.join(D, "data", "tracks", "gc_edges.json")



def read_noheader(path, **kw):
    """polars 2.x names headerless columns column_0, column_1, ...; rename to 1-based column_1, column_2, ... (as used here)."""
    df = pl.read_csv(path, has_header=False, **kw)
    return df.rename({c: f"column_{i + 1}" for i, c in enumerate(df.columns)})

def decile_codes(values, edges):
    v = np.asarray(values, dtype=float)
    d = np.digitize(v, edges)  # 0..9
    d[~np.isfinite(v)] = 10
    return d


def gc_edges(sites_dir, chroms=range(1, 23)):
    """GC decile edges over 1-Mb blocks of all 22 autosomes, computed once and saved; every chromosome reads the same file."""
    paths = [os.path.join(sites_dir, f"chr{i}.gc1mb.parquet") for i in chroms]
    miss = [p for p in paths if not os.path.exists(p)]
    if miss:
        raise SystemExit(f"GC tables missing: {miss}")
    allgc = pl.concat([pl.read_parquet(p) for p in paths]).filter(pl.col("acgt") > 500_000)
    e = np.quantile(allgc["gc"].to_numpy(), np.linspace(0.1, 0.9, 9)).tolist()
    with open(GC_EDGES, "w") as fh:
        json.dump(e, fh)
    print("gc edges", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", type=int)
    ap.add_argument("--sites", default=os.path.join(D, "work", "sites"))
    ap.add_argument("--out", default=os.path.join(D, "work", "feat"))
    ap.add_argument("--gc-edges", action="store_true", help="compute data/tracks/gc_edges.json from all 22 GC tables, then exit")
    ap.add_argument("--slice", type=int, default=20_000_000)
    ap.add_argument("--gc-chroms", default=None, help="test runs only: chromosomes for --gc-edges (default all 22)")
    a = ap.parse_args()
    if a.gc_edges:
        gc_edges(a.sites, [int(x) for x in a.gc_chroms.split(",")] if a.gc_chroms else range(1, 23))
        return
    c = f"chr{a.chrom}"
    os.makedirs(a.out, exist_ok=True)
    L = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(FAI)}[c]
    # lookups built once per chromosome
    reg = pl.read_parquet(os.path.join(D, "data", "tracks", "regional_10kb.parquet"))
    regc = reg.filter(pl.col("chrom") == a.chrom)
    bins = np.full(L // 10_000 + 2, -1, np.int64)
    bins[regc["bin"].to_numpy()] = np.arange(regc.height)
    tv = {col: regc[col].to_numpy().astype(float) for col in ("rt", "recomb_sexavg", "bval")}
    def edges(col):
        v = reg[col].drop_nulls().to_numpy().astype(float)
        v = v[np.isfinite(v)]
        return np.quantile(v, np.linspace(0.1, 0.9, 9))
    te_ = {col: edges(col) for col in tv}
    gcb = pl.read_parquet(os.path.join(a.sites, f"{c}.gc1mb.parquet"))
    gce = np.array(json.load(open(GC_EDGES)))
    gcv = np.where(gcb["acgt"].to_numpy() > 500_000, gcb["gc"].to_numpy(), np.nan)
    h3i = intervals(H3K9, c)
    dni = intervals(DNASE, c, ucsc_bin=True)
    rng = np.random.default_rng(20261203 + a.chrom)
    pf = pq.ParquetFile(os.path.join(a.sites, f"{c}.parquet"))
    w_all = w_smp = None
    tot = {"rows": 0, "n1": 0, "sample": 0, "rt_missing": 0, "rec_missing": 0, "b_missing": 0, "h3k9": 0, "dnase": 0}
    for batch in pf.iter_batches(batch_size=a.slice):
        s = pl.from_arrow(batch)
        out = code_slice(s, a.chrom, L, bins, tv, te_, gcv, gce, h3i, dni, tot)
        t = out.to_arrow()
        if w_all is None:
            w_all = pq.ParquetWriter(os.path.join(a.out, f"{c}.parquet"), t.schema, compression="zstd")
            w_smp = pq.ParquetWriter(os.path.join(a.out, f"sample_{c}.parquet"), t.schema, compression="zstd")
        w_all.write_table(t, row_group_size=2_000_000)
        smp = out.filter(pl.col("n1") == 1)
        smp = smp.filter(pl.Series(rng.random(smp.height) < SAMPLE_RATE))
        w_smp.write_table(smp.to_arrow())
        tot["rows"] += out.height
        tot["n1"] += int(out["n1"].sum())
        tot["sample"] += smp.height
    w_all.close()
    w_smp.close()
    with open(os.path.join(a.out, f"{c}.json"), "w") as fh:
        json.dump(tot, fh, indent=1)
    print(c, tot)


def intervals(path, c, ucsc_bin=False):
    df = read_noheader(path, separator="\t", infer_schema_length=0, quote_char=None)
    o = 1 if ucsc_bin else 0
    df = df.filter(pl.col(f"column_{1 + o}") == c)
    s = df[f"column_{2 + o}"].cast(pl.Int64).to_numpy()
    e = df[f"column_{3 + o}"].cast(pl.Int64).to_numpy()
    order = np.argsort(s)
    return s[order], np.maximum.accumulate(e[order]) if len(e) else e


def in_intervals(iv, pos1):
    s, e = iv
    p0 = pos1 - 1
    out = np.zeros(len(p0), bool)
    if len(s) == 0:
        return out
    i = np.searchsorted(s, p0, side="right") - 1
    ok = i >= 0
    out[ok] = p0[ok] < e[i[ok]]
    return out


def code_slice(s, chrom, L, bins, tv, te_, gcv, gce, h3i, dni, tot):
    pos = s["pos"].to_numpy().astype(np.int64)
    p0 = pos - 1
    ctx = s["ctx"].to_numpy().astype(np.int64)
    alt = ctx % 3
    centre = (ctx // 3) % 2
    flank6 = ctx // 6
    dig = [(flank6 // 4 ** i) % 4 for i in range(6)]  # order -3,-2,-1,+1,+2,+3
    ctx3 = ((dig[2] + 4 * dig[3]) * 2 + centre) * 3 + alt
    ctx5 = ((dig[1] + 4 * dig[2] + 16 * dig[3] + 64 * dig[4]) * 2 + centre) * 3 + alt
    sub6 = centre * 3 + alt  # C: A,G,T -> C>A, C>G, C>T ; T: A,C,G -> T>A, T>C, T>G
    cpg = (centre == 0) & (dig[3] == 2)
    meth = s["meth"].to_numpy().astype(np.int64)
    methx = np.where(cpg, np.minimum(np.where(meth == 17, 16, meth), 16) * 3 + alt, 51)
    flags = s["flags"].to_numpy().astype(np.int64)
    bit = lambda b: (flags >> b) & 1
    bi = bins[p0 // 10_000]
    def track(col):
        out = np.full(len(pos), np.nan)
        ok = bi >= 0
        out[ok] = tv[col][bi[ok]]
        return out
    rt_d = decile_codes(track("rt"), te_["rt"])
    rec_d = decile_codes(track("recomb_sexavg"), te_["recomb_sexavg"])
    b_d = decile_codes(track("bval"), te_["bval"])
    gc_d = decile_codes(gcv[p0 // 1_000_000], gce)
    h3 = in_intervals(h3i, pos)
    dn = in_intervals(dni, pos)
    dend = np.minimum(pos, L - pos) / 1e6
    telo = np.digitize(dend, [1, 5, 10])
    centre_is_s = centre == 0
    alt_is_s = np.where(centre == 0, alt == 1, alt >= 1)  # C: alts A,G,T -> only G (1) is S; T: alts A,C,G -> C (1), G (2) are S
    ws = np.where(~centre_is_s & alt_is_s, 0, np.where(centre_is_s & ~alt_is_s, 1, 2))
    cov_med = s["cov_med"].to_numpy().astype(np.int64)
    covb = np.digitize(cov_med, [20, 25, 30, 35, 40])
    cov10b = np.clip((s["cov10"].to_numpy().astype(np.int64) - 80) // 5, 0, 3)
    umap = s["umap"].to_numpy().astype(np.int64)
    tech = umap * 8 + bit(5) * 4 + bit(6) * 2 + bit(7)
    tcls = np.where(cpg & (alt == 2), 0, np.where(((centre == 0) & (alt == 2)) | ((centre == 1) & (alt == 1)), 1, 2))
    blk = chrom * 1000 + p0 // 1_000_000
    tot["rt_missing"] += int((rt_d == 10).sum())
    tot["rec_missing"] += int((rec_d == 10).sum())
    tot["b_missing"] += int((b_d == 10).sum())
    tot["h3k9"] += int(h3.sum())
    tot["dnase"] += int(dn.sum())
    i16 = lambda x: x.astype(np.int16)
    return pl.DataFrame({
        "pos": s["pos"], "outcome": s["outcome"], "dnm": s["dnm"], "csq": s["csq"],
        "ctx7": i16(ctx), "ctx5": i16(ctx5), "ctx3": i16(ctx3), "sub6": i16(sub6), "methx": i16(methx), "cgi6": i16(bit(2) * 12 + cpg * 6 + sub6),
        "rt6": i16(rt_d * 6 + sub6), "rec6": i16(rec_d * 6 + sub6), "gc6": i16(gc_d * 6 + sub6), "bval6": i16(b_d * 6 + sub6),
        "h3k9_6": i16(h3 * 6 + sub6), "dnase6": i16(dn * 6 + sub6), "telo6": i16(telo * 6 + sub6),
        "tss6": i16(s["tss"].to_numpy().astype(np.int64) * 6 + sub6), "te6": i16(s["te"].to_numpy().astype(np.int64) * 6 + sub6),
        "mcg6": i16(((chrom == 8) & (p0 < 20_000_000)).astype(np.int64) * 6 + sub6),  # Jonsson 2017 8p maternal C>G region
        "g4_6": i16(bit(8) * 6 + sub6), "zdna6": i16(bit(9) * 6 + sub6), "simple6": i16(bit(7) * 6 + sub6),
        "bval": i16(b_d), "rec": i16(rec_d), "ws_rec": i16(ws * 11 + rec_d), "covb": i16(covb), "cov10b": i16(cov10b),
        "tech": i16(tech), "nbr": i16(bit(10)), "tcls": i16(tcls),
        "n1": bit(0).astype(np.int8), "n1s": bit(1).astype(np.int8), "n2": (s["csq"].to_numpy() == 1).astype(np.int8),
        "fold": np.full(len(pos), chrom % 2, np.int8), "block": blk.astype(np.int32),
        "wb": ((p0 // 10_000) % 2).astype(np.int8), "blockix": i16(blk), "blk10": i16(blk % 10),
    })


if __name__ == "__main__":
    main()
