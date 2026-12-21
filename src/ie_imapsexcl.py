#!/usr/bin/env python3
"""Share of gnomAD v4.1 autosomal SNVs that iMAPS's exclusion rules would remove:
A>G/T>C (all, by folded change: reference A, alternative G), CpG islands (UCSC cpgIslandExtUnmasked, ext 'island'), and either.
Region sets (overlapping; a SNV can be in a promoter and a 5' UTR):
  all; promoter = within 1 kb of any GENCODE v49 transcript start; 5' UTR / 3' UTR / intron = gnomAD VEP most severe
  consequence 5_prime_UTR_variant / 3_prime_UTR_variant / intron_variant; CDS = most severe consequence missense, synonymous, stop gained,
  stop lost, start lost, stop retained or incomplete terminal codon; intergenic = no gene consequence (csq none).
Reported for all observed SNVs, and for SNVs passing the Findlay variant filters (no LCR / gap, coverage 25-42, no N within +-5, ancestral).
  ie_imapsexcl.py part <ext> <out> <chrom>... | summary <out>"""
import os, sys, gzip, numpy as np, pandas as pd, duckdb
H = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact"; sys.path.insert(0, H)
from ie_common import *  # noqa
import ie_bins as IB
CDS = ["missense_variant", "synonymous_variant", "stop_gained", "stop_lost", "start_lost", "stop_retained_variant", "incomplete_terminal_codon_variant"]
mode = sys.argv[1]
if mode == "part":
    ext, out = sys.argv[2:4]; CHR = sys.argv[4:]; os.makedirs(out, exist_ok=True)
    tss = []
    with gzip.open(IB.GTF, "rt") as f:
        for l in f:
            if l[0] == "#": continue
            p = l.split("\t", 8)
            if p[2] != "transcript": continue
            c = p[0].replace("chr", "")
            if c in CHR: tss.append((c, int(p[3]) - 1 if p[6] == "+" else int(p[4]) - 1))
    tss = pd.DataFrame(tss, columns=["c", "p"]).drop_duplicates(); idx = fai(FA); con = duckdb.connect(); con.execute("SET threads=8")
    for ch in CHR:
        L = idx["chr" + ch][0]; tp = tss[tss.c == ch].p.to_numpy(); a = np.zeros(L + 1, np.int32)
        np.add.at(a, np.clip(tp - 1000, 0, L), 1); np.add.at(a, np.clip(tp + 1001, 0, L), -1); prom = np.cumsum(a)[:L] > 0
        d = con.execute(f"""SELECT pos, ref, alt, island, csq,
              (NOT lcr AND NOT gapc AND coverage BETWEEN 25 AND 42 AND NOT nwin AND anc_ok) AS ffilt FROM '{ext}/chr{ch}.parquet'""").df()
        ag = ((d.ref == "A") & (d.alt == "G")).to_numpy(); isl = d.island.to_numpy().astype(bool); csq = d.csq.fillna("none").to_numpy()
        sets = {"all": np.ones(len(d), bool), "promoter (TSS +-1 kb)": prom[d.pos.to_numpy() - 1], "5' UTR": csq == "5_prime_UTR_variant",
                "3' UTR": csq == "3_prime_UTR_variant", "CDS": np.isin(csq, CDS), "intron": csq == "intron_variant", "intergenic": csq == "none"}
        rows = []
        for filt, fm in (("all SNVs", np.ones(len(d), bool)), ("Findlay-filtered", d.ffilt.to_numpy().astype(bool))):
            for k, m in sets.items():
                m = m & fm; rows.append(dict(chrom=ch, filt=filt, region=k, n=int(m.sum()), ag=int((m & ag).sum()), isl=int((m & isl).sum()),
                                             either=int((m & (ag | isl)).sum())))
        pd.DataFrame(rows).to_csv(f"{out}/part_chr{ch}.tsv", sep="\t", index=False); print(f"chr{ch}: {len(d):,} SNVs", flush=True)
elif mode == "summary":
    out = sys.argv[2]
    P = pd.concat([pd.read_csv(f"{out}/part_chr{c}.tsv", sep="\t") for c in AUTOS])
    S = P.groupby(["filt", "region"], sort=False)[["n", "ag", "isl", "either"]].sum()
    for k in ("ag", "isl", "either"): S[f"share_{k}"] = S[k] / S.n
    S.reset_index().to_csv(f"{out}/imaps_exclusion_shares.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 200); print(S.round(4).to_string())
