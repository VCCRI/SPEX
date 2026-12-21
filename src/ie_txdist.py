#!/usr/bin/env python3
"""De novo rate by distance to exon, testis expression (GTEx v8 median TPM of the single covering gene: < 1, 1-10, 10-50, >= 50) and
transcription strand. Strand: of the FOLDED reference base (A or C) relative to the gene ('coding' = folded base on the sense strand),
as ie_denovo.py. For CpG transitions each CpG site holds one C per strand, so the C on the sense strand is 'coding'.
Annotation arrays from ie_bins.py. Single-gene positions only (any gene type), no LCR / gap.
De novo: denovo-db v1.6.1 non-SSC genomes (deCODE Jonsson 2017 + MSSNG Yuen 2017 + small studies).
  Classes and denominators: CpG ti (per CpG C, by methylation BED level x island), A>G (per A/T), C>T non-CpG (per non-CpG C/G), other.
Output t1_dnm.tsv. Modes: ie_txdist.py part <out> <chrom>... | ie_txdist.py agg <out>"""
import os, sys, time, numpy as np, pandas as pd
H = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact"; sys.path.insert(0, H)
from ie_common import *  # noqa
import ie_bins as IB
mode = sys.argv[1]
if mode == "part":
    out = sys.argv[2]; CHR = sys.argv[3:]; os.makedirs(out, exist_ok=True)
    Tb = IB.load_tables(CHR)
    dn = IB.load_dnm(f"{DATA}/denovo-db.non-ssc.tsv.gz", out, f"nonssc_{CHR[0]}")
    idx = fai(FA)
    for ch in CHR:
        pf = f"{out}/part_chr{ch}.parquet"
        if os.path.exists(pf): print(f"chr{ch}: cached", flush=True); continue
        t0 = time.time(); L = idx["chr" + ch][0]; seq = read_chrom(FA, "chr" + ch, idx); A = IB.arrays(ch, L, Tb)
        nxt = np.empty(L, np.uint8); nxt[:-1] = seq[1:]; nxt[-1] = ord("N"); prv = np.empty(L, np.uint8); prv[1:] = seq[:-1]; prv[0] = ord("N")
        cpg = ((seq == ord("C")) & (nxt == ord("G"))) | ((seq == ord("G")) & (prv == ord("C")))
        isAT = (seq == ord("A")) | (seq == ord("T")); isCG = (seq == ord("C")) | (seq == ord("G"))
        fplus = (seq == ord("A")) | (seq == ord("C"))                  # folded base (A/C) on the + strand
        ok = (A["gstr"] != 0) & ~A["bad"]
        txs = np.where(fplus, A["gstr"] == 1, A["gstr"] == -1).astype(np.int8)   # 1 coding, 0 template
        # base class for denominators: 0 CpG, 1 A/T, 2 C/G non-CpG
        bcl = np.full(L, -1, np.int8); bcl[isAT] = 1; bcl[isCG] = 2; bcl[cpg] = 0
        key = (((((A["b"].astype(np.int64) * 4 + A["gtc"]) * 4 + A["tpmb"].clip(0)) * 2 + txs) * 4 + A["ml"]) * 2 + A["isl"]) * 3 + bcl.clip(0)
        NK = 11 * 4 * 4 * 2 * 4 * 2 * 3; m = ok & (bcl >= 0) & (A["tpmb"] >= 0)
        site = np.bincount(key[m], minlength=NK)
        d0 = dn[dn.chrom == ch]; q = d0.pos38.to_numpy() - 1; r_, a_ = d0.ref.to_numpy(), d0.alt.to_numpy()
        k = (seq[q] == d0.ref.map(ord).to_numpy()) & m[q]
        ti = ((r_ == "C") & (a_ == "T")) | ((r_ == "G") & (a_ == "A")) | ((r_ == "A") & (a_ == "G")) | ((r_ == "T") & (a_ == "C"))
        dcl = np.where(cpg[q] & ti, 0, np.where(isAT[q] & ti, 1, np.where(isCG[q] & ~cpg[q] & ti, 2, 3)))
        dnm = np.stack([np.bincount(key[q[k & (dcl == c)]], minlength=NK) for c in range(4)])
        Dg = pd.DataFrame(dict(key=np.arange(NK), sites=site, **{f"dnm{c}": dnm[c] for c in range(4)}))
        Dg = Dg[(Dg.sites > 0) | (dnm.sum(0) > 0)].assign(chrom=ch)
        Dg.to_parquet(pf + ".tmp", index=False); os.replace(pf + ".tmp", pf)
        print(f"chr{ch}: single-gene sites {m.sum():,}, DNMs {k.sum():,}; {time.time() - t0:.0f} s", flush=True)

elif mode == "agg":
    out = sys.argv[2]
    have = [c for c in AUTOS if os.path.exists(f"{out}/part_chr{c}.parquet")]
    if len(have) < 22: print(f"WARNING: only chromosomes {have} (test)", flush=True)
    P = pd.concat([pd.read_parquet(f"{out}/part_chr{c}.parquet") for c in have], ignore_index=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    if "kind" in P: P = P[P.kind == "dnm"]
    D = P.astype({"key": np.int64}).groupby("key")[["sites", "dnm0", "dnm1", "dnm2", "dnm3"]].sum().reset_index()
    k = D.key.to_numpy().astype(np.int64); D["bcl"] = k % 3; k //= 3; D["isl"] = k % 2; k //= 2; D["ml"] = k % 4; k //= 4; D["txs"] = k % 2; k //= 2
    D["tpmb"] = k % 4; k //= 4; D["gtc"] = k % 4; k //= 4; D["bin"] = k
    D["dbin"] = np.select([D.bin <= 5, D.bin.isin([6, 7]), D.bin == 8, D.bin == 9], ["exon / 1-50", "51-1000", "1001-5000", ">5000"], "other")
    rows = []
    def rate(x, num, ref):
        n, s = x[num].sum(), x.sites.sum(); return n, s
    # CpG ti, high BED non-island; A>G and C>T non-CpG all positions of their base class
    sel = {"CpG ti H": (D.bcl == 0) & (D.ml == 2) & (D.isl == 0), "A>G": D.bcl == 1, "C>T non-CpG": D.bcl == 2}
    num = {"CpG ti H": "dnm0", "A>G": "dnm1", "C>T non-CpG": "dnm2"}
    for cl, m in sel.items():
        x = D[m & (D.gtc == 0)]
        g = x.groupby(["dbin", "tpmb", "txs"])[[num[cl], "sites"]].sum().reset_index().rename(columns={num[cl]: "dnm"})
        ref = x[x.dbin == ">5000"][[num[cl], "sites"]].sum(); rr = ref[num[cl]] / ref.sites
        g["ratio"] = (g.dnm / g.sites) / rr; se = np.sqrt(1 / g.dnm + 1 / ref[num[cl]]); g["lo"] = g.ratio * np.exp(-1.96 * se); g["hi"] = g.ratio * np.exp(1.96 * se)
        g["cls"] = cl; rows.append(g)
        ga = x.groupby(["dbin", "tpmb"])[[num[cl], "sites"]].sum().reset_index().rename(columns={num[cl]: "dnm"}); ga["ratio"] = (ga.dnm / ga.sites) / rr
        print(f"\n[DNM {cl}, pc single-gene] rate ratio vs pc intron > 5 kb (all TPM, both strands), by distance x testis TPM:")
        print(ga.assign(tpm=np.array(IB.TPMB)[ga.tpmb]).pivot_table(index="dbin", columns="tpm", values="ratio").reindex(columns=IB.TPMB).round(3).to_string())
        print(ga.assign(tpm=np.array(IB.TPMB)[ga.tpmb]).pivot_table(index="dbin", columns="tpm", values="dnm").reindex(columns=IB.TPMB).to_string())
        gs = x.groupby(["dbin", "txs"])[[num[cl], "sites"]].sum().reset_index(); gs["rate"] = gs[num[cl]] / gs.sites
        t = gs.pivot_table(index="dbin", columns="txs", values="rate"); print(f"[DNM {cl}] template / coding rate ratio by distance:\n" + (t[0] / t[1]).round(3).to_string())
    pd.concat(rows).assign(tpm=lambda x: np.array(IB.TPMB)[x.tpmb]).to_csv(f"{out}/t1_dnm.tsv", sep="\t", index=False, float_format="%.5g")
