#!/usr/bin/env python3
"""Is the gnomAD germline methylation BED a better CpG mutability covariate, independently of gnomAD?
The BED's composite weights were fitted on gnomAD CpG variant presence (Chen et al. 2024), so its advantage on gnomAD singletons may be
partly built in. Independent outcome: de novo CpG transition rate (denovo-db v1.6.1 non-SSC genomes: deCODE + MSSNG + small studies).
Methylation sources per CpG cytosine (both the C and the G position, i.e. each strand's C):
  bed  gnomAD methylation BED score 0-15 (also as L / M / H = 0 / 1-5 / >= 6)
  enc  ENCODE adult testis WGBS (ENCSR011HZJ ENCFF715DMX, ENCSR806NNG ENCFF638QVP; bedMethyl, GRCh38), the source Roulette uses;
       two donors pooled (methylated reads / reads), positions with >= 10 reads; deciles and L / M / H = <= 20 / 20-60 / > 60 %
Outcomes: (1) de novo CpG transition rate per CpG cytosine; (2) gnomAD neutral proportion singleton of CpG transitions (Findlay filters,
intergenic >= 25 kb or deep intronic), for comparison. Poisson / binomial deviance explained by each source, and the likelihood-ratio
gain of adding one source to the other (cross-classified cells). Non-island and all CpGs. No LCR / gap.
  ie_methsrc.py <ext> <out>"""
import gzip, os, sys, time, numpy as np, pandas as pd, duckdb
H = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact"; sys.path.insert(0, H)
from ie_common import *  # noqa
import ie_bins as IB
ext, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
ENC = [f"{DATA}/dl_encode_testis/ENCFF715DMX.bed.gz", f"{DATA}/dl_encode_testis/ENCFF638QVP.bed.gz"]
t0 = time.time()
encd = {}
for f in ENC:
    e = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 9, 10], names=["c", "s", "cov", "pct"], dtype={"c": str})
    e = e[e.c.isin(["chr" + c for c in AUTOS])]; e["m"] = e["cov"] * e.pct / 100.0
    for c, g in e.groupby("c"):
        encd.setdefault(c[3:], []).append(g[["s", "cov", "m"]])
    print(f"read {f}: {len(e):,} rows; {time.time() - t0:.0f} s", flush=True)
mb = pd.read_csv(f"{DATA}/methylation.bed", sep="\t", header=None, usecols=[0, 1, 3], names=["c", "s", "score"], dtype={"c": str})
mb["c"] = mb.c.str.replace("chr", "")
Z = np.load(f"{DATA}/intervals.npz")
dn = IB.load_dnm(f"{DATA}/denovo-db.non-ssc.tsv.gz", out, "nonssc")
idx = fai(FA); con = duckdb.connect(); con.execute("SET threads=8")
parts = []
for ch in AUTOS:
    L = idx["chr" + ch][0]; seq = read_chrom(FA, "chr" + ch, idx)
    nxt = np.empty(L, np.uint8); nxt[:-1] = seq[1:]; nxt[-1] = ord("N"); prv = np.empty(L, np.uint8); prv[1:] = seq[:-1]; prv[0] = ord("N")
    cpg = ((seq == ord("C")) & (nxt == ord("G"))) | ((seq == ord("G")) & (prv == ord("C")))
    def mask(k):
        if f"{k}|{ch}|s" not in Z.files: return np.zeros(L, bool)
        a = np.zeros(L + 1, np.int32); np.add.at(a, np.minimum(Z[f"{k}|{ch}|s"], L), 1); np.add.at(a, np.minimum(Z[f"{k}|{ch}|e"], L), -1); return np.cumsum(a)[:L] > 0
    isl = mask("island"); bad = mask("lcr") | mask("gapc")
    bed = np.full(L, -1, np.int16); m = mb[mb.c == ch]; bed[m.s.to_numpy()] = m.score.to_numpy()
    cv = np.zeros(L, np.float64); mm = np.zeros(L, np.float64)
    for g in encd.get(ch, []):
        np.add.at(cv, g.s.to_numpy(), g["cov"].to_numpy()); np.add.at(mm, g.s.to_numpy(), g.m.to_numpy())
    pct = np.where(cv >= 10, 100 * mm / np.maximum(cv, 1), np.nan)
    encd.pop(ch, None)
    pr = np.round(np.nan_to_num(pct), 6)
    encdec = np.where(np.isnan(pct), -1, np.minimum(np.ceil(pr / 10).astype(np.int16) - 1, 9).clip(0))   # deciles (0,10] .. (90,100], 0 in first
    assert bed.max() <= 15
    ok = cpg & ~bad
    key = ((bed.astype(np.int64) + 1) * 11 + (encdec + 1)) * 2 + isl                # bed -1..15, enc -1..9
    NK = 17 * 11 * 2; sites = np.bincount(key[ok], minlength=NK)
    d0 = dn[dn.chrom == ch]; q = d0.pos38.to_numpy() - 1; r_, a_ = d0.ref.to_numpy(), d0.alt.to_numpy()
    ti = ((r_ == "C") & (a_ == "T")) | ((r_ == "G") & (a_ == "A"))
    k = (seq[q] == d0.ref.map(ord).to_numpy()) & ti & ok[q]
    dnm = np.bincount(key[q[k]], minlength=NK)
    # gnomAD neutral CpG transitions
    g = con.execute(f"""SELECT pos, s1 FROM '{ext}/chr{ch}.parquet' e WHERE NOT e.lcr AND NOT e.gapc AND e.coverage BETWEEN 25 AND 42
                        AND NOT e.nwin AND e.anc_ok AND (e.ig25 OR e.region = 'deep_intronic') AND e.mcat != 'N'""").df()
    gp = g.pos.to_numpy() - 1; gk = key[gp]; gsel = ok[gp]
    nsnv = np.bincount(gk[gsel], minlength=NK); ns1 = np.bincount(gk[gsel], weights=g.s1.to_numpy()[gsel], minlength=NK)
    parts.append(pd.DataFrame(dict(key=np.arange(NK), sites=sites, dnm=dnm, nsnv=nsnv, ns1=ns1)))
    print(f"chr{ch}: CpG C sites {ok.sum():,}, ENCODE covered {np.mean(~np.isnan(pct[ok])):.3f}, BED covered {np.mean(bed[ok] >= 0):.3f}, "
          f"CpG ti DNMs {k.sum():,}, neutral CpG ti SNVs {gsel.sum():,}; {time.time() - t0:.0f} s", flush=True)
P = pd.concat(parts).groupby("key").sum().reset_index()
k = P.key.to_numpy().copy(); P["isl"] = k % 2; k //= 2; P["enc"] = k % 11 - 1; P["bed"] = k // 11 - 1
P.to_csv(f"{out}/methsrc_cells.tsv", sep="\t", index=False)
P = P[(P.bed >= 0) & (P.enc >= 0) & (P.sites > 0)].copy()                      # CpGs scored by both sources; non-empty cells
P["bed3"] = np.select([P.bed == 0, P.bed <= 5], ["L", "M"], "H"); P["enc3"] = np.select([P.enc <= 1, P.enc <= 5], ["L", "M"], "H")   # <= 20 / (20, 60] / > 60 %
def pois_dev(y, mu): return 2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))
def bin_dev(s, n, p):
    """binomial deviance vs the saturated model (cells with n = 0 skipped)"""
    k = n > 0; s, n, p = s[k], n[k], np.clip(p[k], 1e-9, 1 - 1e-9); ps = s / n
    xl = lambda a, b: np.where(a > 0, a * np.log(np.where(a > 0, a, 1) / b), 0.0)
    return 2 * np.sum(xl(s, n * p) + xl(n - s, n * (1 - p)))
pd.set_option("display.width", 220)
rows = []
for scope, x in (("non-island", P[P.isl == 0]), ("all CpG", P)):
    tot = x.dnm.sum() / x.sites.sum(); D0 = pois_dev(x.dnm.to_numpy(), x.sites.to_numpy() * tot)
    g0 = x.ns1.sum() / x.nsnv.sum(); B0 = bin_dev(x.ns1.to_numpy(), x.nsnv.to_numpy(), np.full(len(x), g0))
    for lab, cols in (("bed (16)", ["bed"]), ("enc (10)", ["enc"]), ("bed3", ["bed3"]), ("enc3", ["enc3"]), ("bed x enc", ["bed", "enc"]),
                      ("bed3 x enc3", ["bed3", "enc3"])):
        cols2 = cols + (["isl"] if scope == "all CpG" else [])
        g = x.groupby(cols2)[["sites", "dnm", "nsnv", "ns1"]].sum()
        mu = x.join(g[["sites", "dnm"]].rename(columns={"sites": "S", "dnm": "Dn"}), on=cols2); mu = mu.sites * mu.Dn / mu.S
        Dm = pois_dev(x.dnm.to_numpy(), mu.to_numpy())
        pg = x.join((g.ns1 / g.nsnv).rename("pg"), on=cols2).pg.to_numpy(); Bm = bin_dev(x.ns1.to_numpy(), x.nsnv.to_numpy(), pg)
        rows.append(dict(scope=scope, model=lab, cells=int((g.sites > 0).sum()), dnm_dev_explained=(D0 - Dm) / D0, dnm_dev_drop=D0 - Dm,
                         gnomad_dev_explained=(B0 - Bm) / B0, gnomad_dev_drop=B0 - Bm))
    for lab, col in (("bed", "bed3"), ("enc", "enc3")):
        g = x.groupby(col)[["sites", "dnm", "nsnv", "ns1"]].sum(); g["dnm_rate_x1e4"] = 1e4 * g.dnm / g.sites; g["singleton"] = g.ns1 / g.nsnv
        print(f"[{scope}] {lab} L/M/H:\n" + g.round(4).to_string(), flush=True)
R = pd.DataFrame(rows); R.to_csv(f"{out}/methsrc_compare.tsv", sep="\t", index=False, float_format="%.6g")
print("\nDeviance explained (de novo Poisson; gnomAD singleton binomial), on CpGs scored by both sources:\n" + R.round(5).to_string(index=False))
print("\nLR gain of adding one source to the other (de novo deviance drop; df = extra cells):")
for scope in ("non-island", "all CpG"):
    r = R[R.scope == scope].set_index("model")
    for a, b in (("bed (16)", "enc (10)"), ("bed3", "enc3")):
        both = "bed x enc" if a.startswith("bed (") else "bed3 x enc3"
        print(f"  [{scope}] add enc to {a}: {r.dnm_dev_drop[both] - r.dnm_dev_drop[a]:.1f} (df {r.cells[both] - r.cells[a]}); "
              f"add bed to {b}: {r.dnm_dev_drop[both] - r.dnm_dev_drop[b]:.1f} (df {r.cells[both] - r.cells[b]})")
