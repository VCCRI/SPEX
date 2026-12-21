#!/usr/bin/env python3
"""Baseline expected-singleton models as per-SNV phats, same join as SPEX
(chrom, pos, ref_g, alt_g; autosomes). Methylation: gnomAD methylation BED levels in every model (ie_meth.py).
  caps24  CAPS 2024 (Gudkov 2024): proportion singleton of synonymous SNVs per folded 3-mer x alt x methylation (104 cells). Cells with
          no synonymous SNV take the intron_variant proportion (Gudkov used a probit model on intronic data for 4 missing contexts).
  maps    MAPS (Lek 2016; Karczewski 2020; Whiffin 2020 Methods; gnomAD maps()): synonymous proportion singleton per cell regressed on the
          gnomAD 2019 mutation rate mu (mutation_rate_methylation_bins, the base table's mu), weighted by variant count;
          phat = a + b mu. mu is keyed on methylation 0/1/2; BED L/M/H is mapped to 0/1/2 (deviation: mu's own bins came from the v2 source).
  imaps   iMAPS (Findlay 2024) arm a: ie_fit.py --fits a_ig --test parent --meth bed (IG >= 25 kb neutral, Findlay filters, no islands,
          +-5 contexts, DNase x H3K9me3, FDR 0.2). Island SNVs get the non-island value; elig_imaps = Findlay's variant filters (no LCR,
          gap, coverage 25-42, no N within +-5, ref = ancestral, not island, not A>G/T>C) so the exact iMAPS arm can be taken downstream.
Synonymous / intron = ext csq (worst consequence, as the ext tables carry it).
Modes:
  ie_baselines.py fit <ext> <out>                         caps24 + maps tables (autosomes) -> <out>/caps24.tsv, maps.tsv, mu.tsv
  ie_baselines.py apply <ext> <out> <imaps_fit> <chrom>...  per SNV -> <out>/phat_base_chr<c>.parquet, agg_chr<c>.parquet"""
import os, sys, time, numpy as np, pandas as pd, duckdb
sys.path.insert(0, "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact")
from ie_common import AUTOS, SRC, CX  # noqa
from ie_meth import mbed
from ie_keys import keys, chg_code
BASE = f"{CX}/data/gnomad_pipeline/base_table/gnomad_v4.1_genomes_base_table_all_20261011_methfix.parquet"
LVL = {"N": 0, "L": 0, "M": 1, "H": 2}     # BED level -> methylation_level of the 104-cell tables (non-CpG-ti = 0)
KEY = ["context", "ref", "alt", "methylation_level"]
MINP = 500
con = duckdb.connect(); con.execute(f"SET threads={int(os.environ.get('PBS_NCPUS', '8'))}")
if os.environ.get("PBS_JOBFS"): con.execute(f"SET temp_directory='{os.environ['PBS_JOBFS']}/duckdb_tmp'")
def cell(d, ch):
    """add BED methylation, the 3-mer cell key and Findlay filter flags"""
    d["mbed"], d["bed_missing"] = mbed(d.pos.to_numpy(), d.mcat.to_numpy(), ch)
    d["context"] = d.ctx.str[4:7]; d["methylation_level"] = d.mbed.map(LVL).astype(np.int64)
    return d

mode = sys.argv[1]
if mode == "fit":
    ext, out = sys.argv[2:4]; os.makedirs(out, exist_ok=True); parts = []
    for ch in AUTOS:
        d = con.execute(f"SELECT pos, ref, alt, ctx, mcat, s1, csq FROM '{ext}/chr{ch}.parquet' "
                        f"WHERE csq IN ('synonymous_variant', 'intron_variant')").df()
        d = cell(d, ch)
        parts.append(d.groupby(["csq"] + KEY, as_index=False).agg(s=("s1", "sum"), n=("s1", "size")))
        print(f"chr{ch}: {len(d):,} syn + intron SNVs; BED missing {int(d.bed_missing.sum()):,}", flush=True)
    C = pd.concat(parts).groupby(["csq"] + KEY, as_index=False)[["s", "n"]].sum()
    mu = con.execute(f"SELECT DISTINCT context, ref, alt, methylation_level, mu FROM '{BASE}' WHERE locus LIKE 'chr21:%' AND mu IS NOT NULL").df()
    assert len(mu) == 104 and not mu.duplicated(KEY).any(), len(mu)
    mu.to_csv(f"{out}/mu.tsv", sep="\t", index=False)
    syn = C[C.csq == "synonymous_variant"].drop(columns="csq"); itr = C[C.csq == "intron_variant"].drop(columns="csq")
    T = mu[KEY].merge(syn, on=KEY, how="left").merge(itr, on=KEY, how="left", suffixes=("", "_intron"))
    T[["s", "n"]] = T[["s", "n"]].fillna(0).astype(np.int64)
    lost = int(syn.n.sum() - T.n.sum()); print(f"caps24: synonymous SNVs outside the 104 cells (N in 3-mer etc.) {lost:,}", flush=True)
    T["source"] = np.where(T.n > 0, "synonymous", "intron")
    T["phat"] = np.where(T.n > 0, T.s / T.n.clip(lower=1), T.s_intron / T.n_intron)
    assert T.phat.notna().all(), T[T.phat.isna()]
    T.to_csv(f"{out}/caps24.tsv", sep="\t", index=False)
    print(f"caps24: min synonymous n per cell {int(T.n.min()):,}", flush=True)
    print(f"caps24: {len(T)} cells; filled from intron {int((T.source == 'intron').sum())}; syn SNVs {T.n.sum():,}", flush=True)
    # MAPS: weighted least squares of syn proportion singleton on mu (weights = variant count), as gnomAD maps()
    M = mu.merge(syn, on=KEY, how="inner"); M = M[M.n > 0]; w = M.n.to_numpy(float); x = M.mu.to_numpy(); y = (M.s / M.n).to_numpy()
    X = np.column_stack([np.ones_like(x), x]); b = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
    R = mu.copy(); R["phat"] = b[0] + b[1] * R.mu
    R = R.merge(syn, on=KEY, how="left"); R.to_csv(f"{out}/maps.tsv", sep="\t", index=False)
    r2 = 1 - np.sum(w * (y - X @ b) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2)
    open(f"{out}/maps_fit.txt", "w").write(f"intercept\t{b[0]:.6g}\nslope\t{b[1]:.6g}\nweighted_R2\t{r2:.4f}\ncells\t{len(M)}\n")
    print(f"maps: phat = {b[0]:.4f} + {b[1]:.4g} mu (weighted R2 {r2:.3f}, {len(M)} cells); phat range {R.phat.min():.3f}-{R.phat.max():.3f}", flush=True)
    assert R.phat.between(0, 1).all()
elif mode == "apply":
    ext, out, imf = sys.argv[2:5]; chroms = sys.argv[5:]; os.makedirs(out, exist_ok=True)
    T24 = pd.read_csv(f"{out}/caps24.tsv", sep="\t"); TM = pd.read_csv(f"{out}/maps.tsv", sep="\t")
    C24 = T24.set_index(KEY).phat; MP = TM.set_index(KEY).phat
    # SNVs whose 3-mer has N (not among the 104 cells): change x methylation pooled synonymous proportion (both models; flagged ctx_n)
    CHG = T24[T24.n > 0].groupby(["ref", "alt", "methylation_level"]).apply(lambda x: x.s.sum() / x.n.sum())
    l1 = pd.read_parquet(f"{imf}/a_ig_level1.parquet").set_index("key")       # as ie_apply.py lookup(), arm a (island bit 0)
    fb = [l1[["n", "s"]]] + [l1[["n", "s"]].groupby(l1.index // dv).sum() for dv in (2, 4, 8, 32)]
    chg = l1[["n", "s"]].groupby((l1.index // 32) % 6).sum()
    sig = {k: pd.read_parquet(f"{imf}/a_ig_level{k}_sig.parquet").set_index("key") for k in range(2, 6)}
    def imaps(K, V, CHGCODE):
        """V[k]: +-k window has only A/C/G/T (an N makes ie_keys codes alias another context); invalid levels are skipped,
        no valid parent -> change-only fallback (lvl -5)"""
        n = len(K[1]); ph = np.full(n, np.nan); lvl = np.zeros(n, np.int8)
        for j, (dv, tab) in enumerate(zip((1, 2, 4, 8, 32), fb)):
            i = tab.index.get_indexer(K[1] // dv); ok = (i >= 0) & np.isnan(ph) & V[1]
            nn_ = np.where(i >= 0, tab.n.to_numpy()[np.maximum(i, 0)], 0); ok &= (nn_ >= (MINP if j < 4 else 1))
            ph[ok] = (tab.s.to_numpy() / tab.n.to_numpy())[i[ok]]; lvl[ok] = -j if j else 1
        miss = np.isnan(ph)
        if miss.any():
            i = chg.index.get_indexer(CHGCODE[miss]); ph[miss] = (chg.s / chg.n).to_numpy()[i]; lvl[miss] = -5
        for k in range(2, 6):
            i = sig[k].index.get_indexer(K[k]); ok = (i >= 0) & V[k]; ph[ok] = sig[k].phat.to_numpy()[i[ok]]; lvl[ok] = k
        return ph, lvl
    for ch in chroms:
        t0 = time.time()
        d = con.execute(f"""SELECT e.pos, e.ref, e.alt, e.ctx, e.mcat, e.s1, e.csq, e.region, e.island, e.dnase, e.h3k9, e.ag, e.block,
              (NOT e.lcr AND NOT e.gapc AND e.coverage BETWEEN 25 AND 42 AND NOT e.nwin AND e.anc_ok) AS ffilt, e.ig25, v.ref_g, v.alt_g
            FROM '{ext}/chr{ch}.parquet' e LEFT JOIN (SELECT pos, alt, ref_g, alt_g FROM '{SRC}' WHERE chrom = '{ch}') v
              ON e.pos = v.pos AND e.alt = v.alt""").df().sort_values("pos", kind="stable").reset_index(drop=True)
        nsrc = con.execute(f"SELECT count(*) FROM '{SRC}' WHERE chrom = '{ch}'").fetchone()[0]
        assert len(d) == nsrc, (ch, len(d), nsrc); assert d.ref_g.notna().all(), ("SRC join failed", ch)
        d = cell(d, ch); idx = pd.MultiIndex.from_frame(d[KEY])
        p24 = C24.reindex(idx).to_numpy(); pm = MP.reindex(idx).to_numpy()
        ctx_n = np.isnan(p24) | np.isnan(pm)
        if ctx_n.any():
            assert d.context[ctx_n].str.contains("[^ACGT]").all(), d.loc[ctx_n & ~d.context.str.contains("[^ACGT]"), KEY].drop_duplicates()
            fbv = CHG.reindex(pd.MultiIndex.from_frame(d.loc[ctx_n, ["ref", "alt", "methylation_level"]])).to_numpy(); p24[ctx_n] = fbv; pm[ctx_n] = fbv
        K = keys(d.ctx.to_numpy(), d.ref.to_numpy(), d.alt.to_numpy(), d.mbed.to_numpy(), d.dnase.to_numpy(), d.h3k9.to_numpy(), np.zeros(len(d), bool))
        W = np.frombuffer(d.ctx.to_numpy().astype("S11").tobytes(), np.uint8).reshape(-1, 11); okb = np.isin(W, np.frombuffer(b"ACGT", np.uint8))
        V = {k: okb[:, 5 - k:6 + k].all(axis=1) for k in range(1, 6)}
        pim, lim = imaps(K, V, chg_code(d.ref.to_numpy(), d.alt.to_numpy()))
        for nm, p in (("caps24", p24), ("maps", pm), ("imaps", pim)): assert not np.isnan(p).any(), (nm, ch, int(np.isnan(p).sum()))
        elig = (d.ffilt & ~d.island & ~d.ag).to_numpy()
        o = pd.DataFrame(dict(chrom=ch, pos=d.pos.to_numpy(np.int32), ref_g=d.ref_g, alt_g=d.alt_g, phat_caps24=p24.astype(np.float32),
                              phat_maps=pm.astype(np.float32), phat_imaps=pim.astype(np.float32), lvl_imaps=lim, elig_imaps=elig, ctx_n=ctx_n,
                              mbed=d.mbed, bed_missing=d.bed_missing))
        o.to_parquet(f"{out}/phat_base_chr{ch}.parquet", index=False)
        a_ = pd.DataFrame(dict(csq=d.csq.fillna("none"), region=d.region, cpgti=d.mbed != "N", island=d.island, elig_imaps=elig,
                               neutral_ig=d.ffilt & d.ig25, block=d.block, n=1, s1=d.s1.astype(np.int64), caps24=p24, maps=pm, imaps=pim))
        ag_ = a_.groupby(["csq", "region", "cpgti", "island", "elig_imaps", "neutral_ig", "block"], as_index=False, dropna=False).sum()
        assert ag_.n.sum() == len(d), ("agg lost rows", ch); ag_.assign(chrom=ch).to_parquet(f"{out}/agg_chr{ch}.parquet", index=False)
        print(f"chr{ch}: {len(o):,} SNVs, {time.time() - t0:.0f}s; imaps lvl {pd.Series(lim).value_counts(normalize=True).sort_index().round(3).to_dict()}; "
              f"ctx_n {int(ctx_n.sum()):,}; window-N {int((~V[5]).sum()):,}; bed_missing {int(d.bed_missing.sum()):,} "
              f"(ref_g G {int((d.bed_missing & (d.ref_g == 'G')).sum()):,} / CpG ti ref_g G {int(((d.mbed != 'N') & (d.ref_g == 'G')).sum()):,}); mean phat caps24 {p24.mean():.4f} maps {pm.mean():.4f} imaps {pim.mean():.4f}", flush=True)
else:
    raise SystemExit(__doc__)
