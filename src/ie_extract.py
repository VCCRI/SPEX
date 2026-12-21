#!/usr/bin/env python3
"""Per-chromosome annotation for the iMAPS-style pipeline.  ie_extract.py <outdir> <chrom> [<chrom> ...]
For every SNV of benchmark/work/gnomad41_shap_gw.parquet: +-5 nt reference context folded to the strand where the reference base is A or C
(Findlay: ancestral base A or C; we require ref = ancestral for the exact arm, so the same strand), folded alt, methylation category for CpG
transitions (our methylation_level 0/1/2 = L/M/H; Findlay's 'missing' cannot be told from low here), DNase / H3K9me3 / UCSC island / LCR /
gap-centromere / ig25 flags, ancestral match (Ensembl GRCh38 ancestor, upper-cased), N in window, coverage, region (strata), s1, ag pair, block."""
import os, sys, time, numpy as np, pandas as pd, duckdb
sys.path.insert(0, "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact"); from ie_common import *  # noqa
out = sys.argv[1]; chroms = sys.argv[2:]; os.makedirs(out, exist_ok=True)
Z = np.load(f"{DATA}/intervals.npz"); IV = lambda k, c: (Z[f"{k}|{c}|s"], Z[f"{k}|{c}|e"]) if f"{k}|{c}|s" in Z.files else (np.zeros(0, np.int64),) * 2
idx = fai(FA); con = duckdb.connect(); con.execute("SET threads=8")
ANC = f"{DATA}/homo_sapiens_ancestor_GRCh38"
for ch in chroms:
    t0 = time.time()
    v = con.execute(f"""SELECT v.pos, v.ref_g, v.alt_g, v.ref, v.alt, v.methylation_level AS ml, CAST(v.AC = 1 AS TINYINT) AS s1,
          st.coverage, coalesce(st.region, 'none') AS region, coalesce(v.worst_csq_all, 'none') AS csq, coalesce(st.cpg_island, false) AS isl_ours
        FROM '{SRC}' v LEFT JOIN (SELECT pos, alt, coverage, region, cpg_island FROM '{STRATA}' WHERE chrom = '{ch}') st ON v.pos = st.pos AND v.alt = st.alt
        WHERE v.chrom = '{ch}'""").df()
    seq = read_chrom(FA, "chr" + ch, idx); pos0 = v.pos.to_numpy(np.int64) - 1
    W = np.stack([seq[np.clip(pos0 + o, 0, len(seq) - 1)] for o in range(-FLANK, FLANK + 1)], 1)    # (n, 11) uint8, + strand
    assert (W[:, FLANK] == np.frombuffer(v.ref_g.str.cat().encode(), np.uint8)).all(), "centre base != ref_g"
    rev = np.isin(W[:, FLANK], np.frombuffer(b"GT", np.uint8))
    Wf = W.copy(); Wf[rev] = np.frombuffer(bytes(W[rev][:, ::-1].tobytes()).translate(COMP), np.uint8).reshape(-1, 2 * FLANK + 1)
    ctx = Wf.view(f"S{2 * FLANK + 1}").ravel().astype(str)
    ref_f = Wf[:, FLANK].view("S1").astype(str)
    alt_g = v.alt_g.to_numpy().astype(str); alt_f = np.where(rev, np.char.translate(alt_g, str.maketrans("ACGT", "TGCA")), alt_g)
    assert (ref_f == v.ref.to_numpy()).all() and (alt_f == v.alt.to_numpy()).all(), "fold differs from parquet ref/alt"
    nwin = (Wf == ord("N")).any(1)
    cpgti = (ref_f == "C") & (alt_f == "T") & (Wf[:, FLANK + 1] == ord("G"))
    mcat = np.where(cpgti, np.array(["L", "M", "H"])[np.clip(np.nan_to_num(v.ml.to_numpy(np.float64), nan=0).astype(np.int64), 0, 2)], "N")
    afile = f"{ANC}/homo_sapiens_ancestor_{ch}.fa"
    if os.path.exists(afile):
        aseq = np.frombuffer(b"".join(l.strip().encode() for l in open(afile) if not l.startswith(">")), np.uint8) & 0xDF
        anc_ok = (pos0 < len(aseq)) & (aseq[np.clip(pos0, 0, len(aseq) - 1)] == W[:, FLANK])
    else:
        anc_ok = np.zeros(len(v), bool); print("WARNING no ancestor file", afile, flush=True)
    f = {k: inside(pos0, *IV(k, ch)) for k in ("dnase", "h3k9", "island", "lcr", "gapc", "ig25")}
    o = pd.DataFrame(dict(pos=v.pos.to_numpy(np.int32), ref=v.ref, alt=v.alt, ctx=ctx, mcat=mcat, s1=v.s1.to_numpy(np.int8),
                          coverage=v.coverage.to_numpy(np.float32), region=v.region, csq=v.csq, isl_ours=v.isl_ours, anc_ok=anc_ok, nwin=nwin,
                          ag=(v.ref.to_numpy() == "A") & (v.alt.to_numpy() == "G"), block=(v.pos.to_numpy() // 1_000_000).astype(np.int32), **f))
    o.to_parquet(f"{out}/chr{ch}.parquet", index=False)
    print(f"chr{ch}: {len(o):,} SNVs, {time.time() - t0:.0f}s; anc_ok {anc_ok.mean():.3f}, nwin {nwin.mean():.5f}, " +
          ", ".join(f"{k} {f[k].mean():.3f}" for k in f) + f"; island ours vs UCSC agree {(o.isl_ours == o.island).mean():.4f}", flush=True)
