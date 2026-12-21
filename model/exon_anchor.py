#!/usr/bin/env python3
"""Exon anchor checks -> notes/exon_anchor_checks.md and work/anchor/*.tsv.

(1) offsets by distance bin only (5, classes pooled) vs the 35 bin x cls7 offsets, under C11 and C11dn: held-out rms z.
(2) anchor sensitivity: the 35 offsets fitted from all cohorts, deCODE + MSSNG only, or leaving the evaluated study out;
    exonic / CDS O/E by held-out study and CAPS (ie == 2) syn, mis - syn, LoF - syn under each.
(3) de novo O/E by study for CDS, UTRs, other exon and intronic 1-10 ... 201-500 bp under C11 and V5.

Offsets as dnm_offsets.py: log((O + 20) / (Es + 20)) per training fold t, Es from that fold's in-sample rates (work/q32 cells E0
for C11, work/q32_c11dn/q32 cells E3 for C11dn), applied to the other fold's rows (work/q34 cells, held out). The pooled
all-cohort 35-offset version reproduces V1 fine / V5 (checked against E_v1f / E_v5). Study O/E: Es = the study's de novos in the
fold x the fold's share of sum m (dnm_study_oe.py). CAPS: per-SNV m and eb rebuilt from export_q32 (C11 ea, eb) and
work/anchor/mdn (C11dn + V5 offsets m_ho; C11dn sigmoid(eb) recovered from V4 phat), then phat recomputed with each offset table.
"""
import json
import os

import numpy as np
import polars as pl

from build_sites import BASE

os.chdir(os.path.dirname(os.path.abspath(__file__)))
K = 20
DB = ["intergenic", "exonic", "1-10", "11-50", "51-200", "201-500", "501-1000", "1001-5000", ">5000"]
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
cls7 = pl.when(pl.col("tcls") == 0).then(6).otherwise(pl.col("sub6")).cast(pl.Int64).alias("cls7")
BASES = {"C11": ("work/q32", "E0", "E_v0", "E_v1f", "work/v1fine"), "C11dn": ("work/q32_c11dn/q32", "E3", "E_v4", "E_v5", "work/v1fine_c11dn")}
GROUPS = ["deCODE", "MSSNG", "SSC probands", "SSC siblings", "GoNL", "other"]

d = pl.read_parquet("data/tracks/dnm.parquet").with_columns(pl.col("sample").str.extract(r"\.([ps])\d$").alias("role"))
d = d.with_columns(pl.when(pl.col("role") == "p").then(pl.lit("SSC probands")).when(pl.col("role") == "s").then(pl.lit("SSC siblings"))
                   .when(pl.col("study") == "Jonsson2017").then(pl.lit("deCODE")).when(pl.col("study") == "Yuen2017").then(pl.lit("MSSNG"))
                   .when(pl.col("study") == "GONL").then(pl.lit("GoNL")).otherwise(pl.lit("other")).alias("group"),
                   pl.col("ref").replace_strict(CODE).cast(pl.Int8).alias("ref_g"), pl.col("alt").replace_strict(CODE).cast(pl.Int8).alias("alt_g"))
dn = []
for c in range(1, 23):
    r = pl.read_parquet(f"work/q32/dn_chr{c}.parquet").with_columns(pl.lit(c, pl.Int8).alias("chrom"))
    mm = pl.read_parquet(f"work/featr/dnsample_chr{c}.parquet", columns=["pos", "dnm"])
    s = pl.read_parquet(f"work/featr_x/dnsample_chr{c}.parquet", columns=["pos", "reg10"])
    rg = mm.hstack(s.select("reg10")).filter(pl.col("dnm") > 0).select("pos", "reg10").unique("pos")
    dn.append(r.join(rg, on="pos", how="left"))
dn = pl.concat(dn)
assert dn.select("chrom", "pos", "ref_g", "alt_g").is_duplicated().sum() == 0
assert dn["reg10"].null_count() == 0
j = d.join(dn.select("chrom", "pos", "ref_g", "alt_g", "sub6", "tcls", "dbin", "fold", "reg10"), on=["chrom", "pos", "ref_g", "alt_g"], how="inner")
J = j.with_columns(cls7).select("group", "fold", "dbin", "reg10", "cls7")
n_rows, n_dn = int(dn["dnm"].sum()), J.height
print(n_dn, "of", d.height, "study de novos matched;", n_rows, "de novos in the cells")

C = pl.concat([pl.read_parquet(f"work/q34/cells_chr{c}.parquet") for c in range(1, 23)]).with_columns(cls7)
C = C.group_by("fold", "dbin", "reg10", "cls7").agg(pl.col("O").sum(), *[pl.col(f"E_{v}").sum() for v in ("v0", "v1f", "v4", "v5")])


def keyexpr(scheme):
    return pl.col("dbin") * 10 + (pl.col("cls7") if scheme == "fine" else 0)


def offsets(base, scheme, groups):
    """per training fold t: {key: offset} for dbin 1-5; groups None = all de novos (row counts, as V1 fine)."""
    dq, ec = BASES[base][:2]
    q = pl.concat([pl.read_parquet(f"{dq}/cells_chr{c}.parquet") for c in range(1, 23)]).filter(pl.col("fold") == pl.col("t"))
    q = q.with_columns(cls7).with_columns(keyexpr(scheme).alias("key"), (pl.col(ec) / pl.col(ec).sum().over("t")).alias("sh"))
    out = {}
    for t in (0, 1):
        qt = q.filter((pl.col("t") == t) & pl.col("dbin").is_between(1, 5)).group_by("key").agg(pl.col("O").sum(), pl.col("sh").sum())
        if groups is None:
            N = q.filter(pl.col("t") == t)["O"].sum()
            o = qt.select("key", "O")
        else:
            jt = J.filter((pl.col("fold") == t) & pl.col("group").is_in(groups))
            N = jt.height
            o = jt.filter(pl.col("dbin").is_between(1, 5)).with_columns(keyexpr(scheme).alias("key")).group_by("key").len("O")
        qt = qt.drop("O").join(o, on="key", how="left").fill_null(0)
        out[t] = dict(zip(qt["key"].to_list(), np.log((qt["O"].to_numpy() + K) / (qt["sh"].to_numpy() * N + K))))
    return out


def held(base, off, scheme):
    """C with column E = held-out rate of `base` times exp(offset of the other fold), and S = share within the fold."""
    e = BASES[base][2]
    k = C.with_columns(keyexpr(scheme).alias("key"))
    if off is None:
        f = pl.lit(1.0)
    else:
        rows = [(fo, key, float(np.exp(v))) for fo in (0, 1) for key, v in off[1 - fo].items()]
        f = None
        k = k.join(pl.DataFrame(rows, schema=["fold", "key", "x"], orient="row").with_columns(pl.col("fold").cast(k["fold"].dtype),
                                                                                               pl.col("key").cast(k["key"].dtype)),
                   on=["fold", "key"], how="left").with_columns(pl.col("x").fill_null(1.0))
        f = pl.col("x")
    k = k.with_columns((pl.col(e) * f).alias("E"))
    return k.with_columns((pl.col("E") / pl.col("E").sum().over("fold")).alias("S"))


def rmsz(k):
    t = k.with_columns((pl.col("S") * pl.col("O").sum().over("fold")).alias("Es"))
    g = t.filter(pl.col("dbin") > 0).group_by("dbin").agg(pl.col("O").sum(), pl.col("Es").sum())
    cc = t.filter(pl.col("dbin") > 0).group_by("dbin", "cls7").agg(pl.col("O").sum(), pl.col("Es").sum())
    z = lambda x: float(np.sqrt(((x["O"] - x["Es"]) ** 2 / x["Es"]).mean()))
    r = t.group_by("dbin").agg(pl.col("O").sum(), pl.col("Es").sum()).sort("dbin")
    oe = (r["O"] / r["Es"]).to_numpy()
    return z(g), z(cc), oe


def study_oe(k, where, groups=GROUPS):
    """O/E of each study group in rows `where` (cells filter), folds pooled."""
    sh = k.filter(where).group_by("fold").agg(pl.col("S").sum().alias("s"))
    tot = J.group_by("group", "fold").len("TO")
    o = J.filter(where).group_by("group", "fold").len("O")
    t = tot.join(sh, on="fold").join(o, on=["group", "fold"], how="left").fill_null(0).with_columns((pl.col("TO") * pl.col("s")).alias("Es"))
    t = t.group_by("group").agg(pl.col("O").sum(), pl.col("Es").sum())
    return {r["group"]: (r["O"], r["O"] / r["Es"], np.sqrt(r["O"]) / r["Es"]) for r in t.iter_rows(named=True) if r["group"] in groups}


L = ["# Exon anchor checks (paper request 2026-12-14)", "",
     "Held out by chromosome parity throughout: offsets fitted on the training fold's de novos under that fold's fit, applied to the",
     "other fold. K = 20 as V1 fine / V5. Script exon_anchor.py; TSVs in work/anchor/.", "",
     f"De novos: {n_rows:,} in the rate cells; {n_dn:,} of {d.height:,} study records matched to a site (same chromosome, position, ref",
     "and alt), used for the per-study numbers. Groups: deCODE (Jonsson2017), MSSNG (Yuen2017), SSC probands and SSC siblings (Turner",
     "2016/2017, Werling 2018 by sample suffix), GoNL; other = Yuen2016, Michaelson2012, Conrad2011, Besenbacher2014.", ""]

# (1)
chk = {}
L += ["## 1. Offsets by distance bin only vs bin x class", "",
      "| base | offsets | rms z, 8 genic bins | rms z, 56 bin x class cells | exonic O/E | 1-10 | 11-50 | 51-200 | 201-500 |",
      "|---|---|---|---|---|---|---|---|---|"]
for base in BASES:
    for lab, scheme, off in (("none", "fine", None), ("5 by bin", "bin", offsets(base, "bin", None)), ("35 bin x cls7", "fine", offsets(base, "fine", None))):
        k = held(base, off, scheme)
        if lab == "35 bin x cls7":
            ref = BASES[base][3]
            dd = float(((k["E"] - k[ref]).abs() / k[ref]).max())
            assert dd < 1e-6, (base, dd)
            chk[base] = dd
        z, zc, oe = rmsz(k)
        L.append(f"| {base} | {lab} | {z:.2f} | {zc:.2f} | " + " | ".join(f"{x:.3f}" for x in oe[1:6]) + " |")
L += ["", f"The 35-offset rows reproduce V1 fine (C11) and V5 (C11dn) rates: max relative difference {max(chk.values()):.1e}.", ""]

# (2)
EX, CDS = pl.col("dbin") == 1, pl.col("reg10") == 1
variants = [("all cohorts", lambda g: None), ("deCODE + MSSNG", lambda g: ["deCODE", "MSSNG"]),
            ("leave study out", lambda g: [x for x in GROUPS if x != g])]
rows2 = []
for base in BASES:
    base_k = held(base, None, "fine")
    oe_ex0, oe_cds0 = study_oe(base_k, EX), study_oe(base_k, CDS)
    for g in GROUPS[:5]:
        rows2.append((base, "none", g, oe_ex0[g], oe_cds0[g]))
    for lab, sel in variants:
        cache = {}
        for g in GROUPS[:5]:
            gs = sel(g)
            key = tuple(gs) if gs else None
            if key not in cache:
                k = held(base, offsets(base, "fine", gs), "fine")
                cache[key] = (study_oe(k, EX), study_oe(k, CDS))
            ex, cd = cache[key]
            rows2.append((base, lab, g, ex[g], cd[g]))
t2 = pl.DataFrame([(b, v, g, ex[0], ex[1], ex[2], cd[0], cd[1], cd[2]) for b, v, g, ex, cd in rows2],
                  schema=["base", "offsets", "study", "O_exonic", "oe_exonic", "se_exonic", "O_cds", "oe_cds", "se_cds"], orient="row")
os.makedirs("work/anchor", exist_ok=True)
t2.write_csv("work/anchor/study_oe_by_offsets.tsv", separator="\t")
L += ["## 2. Anchor sensitivity: offsets from all cohorts, deCODE + MSSNG only, or leaving the evaluated study out", "",
      "Exonic (all exonic sites) and CDS de novo O/E of each study, held out (Poisson SE). 'leave study out' fits the offsets",
      "without the study shown in that row (and without nothing else), so each row is out of sample for that study.", ""]
for base in BASES:
    L += [f"### under {base}", "", "| study | exonic: none | all cohorts | deCODE + MSSNG | leave out | CDS: none | all cohorts | deCODE + MSSNG | leave out |",
          "|---|---|---|---|---|---|---|---|---|"]
    for g in GROUPS[:5]:
        r = t2.filter((pl.col("base") == base) & (pl.col("study") == g))
        v = {x["offsets"]: x for x in r.iter_rows(named=True)}
        order = ["none", "all cohorts", "deCODE + MSSNG", "leave study out"]
        L.append(f"| {g} ({v['none']['O_cds']:,} CDS) | " + " | ".join(f"{v[o]['oe_exonic']:.3f} ({v[o]['se_exonic']:.3f})" for o in order) + " | "
                 + " | ".join(f"{v[o]['oe_cds']:.3f} ({v[o]['se_cds']:.3f})" for o in order) + " |")
    L.append("")

# CAPS under each offset table (ie == 2), per-SNV phat rebuilt
th = {b: {t: np.exp(np.clip(np.log(np.asarray(json.load(open(f"work/fit/{b}_f{t}/params.json"))["theta"])), -12, 6)) for t in (0, 1)} for b in BASES}


def g_(m, tq):
    l1p = np.log1p(m * tq)
    return np.exp(np.log(m) - (1 / tq + 1) * l1p) / -np.expm1(-l1p / tq)


canon = ["stop_gained", "splice_donor_variant", "splice_acceptor_variant"]
rows = []
for c in range(1, 23):
    q = pl.read_parquet(f"work/export_v1ss/chr{c}.parquet", columns=["pos", "ref_g", "alt_g", "cls", "ie", "single"])
    x = pl.read_parquet(f"work/export_q32/chr{c}.parquet", columns=["pos", "alt_g", "sub6", "tcls", "dbin", "ea", "eb", "phat_c11", "phat_c11dn_fine"])
    v4 = pl.read_parquet(f"work/q32_c11dn/export_q32/chr{c}.parquet", columns=["pos", "alt_g", "phat_c11nx"])
    z = pl.read_parquet(f"work/q50/obs_chr{c}.parquet", columns=["pos", "alt_g", "phat_c11", "phat_v4", "dl_v1", "dl_v5"])
    assert (z["pos"] == q["pos"]).all() and (z["alt_g"] == q["alt_g"]).all()
    assert (x["pos"] == q["pos"]).all() and (v4["pos"] == q["pos"]).all() and (x["alt_g"] == q["alt_g"]).all()
    e = q.hstack(x.select("sub6", "tcls", "dbin", "ea", "eb", "phat_c11", "phat_c11dn_fine")).with_columns(v4["phat_c11nx"], z["phat_c11"].alias("phat_c11q"), z["phat_v4"].alias("phat_v4q"), z["dl_v1"], z["dl_v5"]).with_row_index("i")
    e = e.filter((pl.col("ie") == 2) & pl.col("cls").is_in([1, 2, 3]))
    m = pl.read_parquet(f"work/anchor/mdn_chr{c}.parquet")
    e = e.join(m.rename({"dbin": "dbin_m"}), on=["pos", "alt_g"], how="left")
    near = e["dbin"].is_between(1, 5).to_numpy()
    assert e.filter(pl.Series(near))["m_ho"].null_count() == 0 and (e.filter(pl.Series(near))["dbin_m"] == e.filter(pl.Series(near))["dbin"]).all()
    b = (pl.scan_parquet(BASE).select("locus", "alleles", "AC", "filters", "worst_csq")
         .filter(pl.col("locus").str.starts_with(f"chr{c}:") & (pl.col("AC") > 0) & (pl.col("filters") == "PASS"))
         .with_columns(pl.col("locus").str.split(":").list.get(1).cast(pl.Int32).alias("pos"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 1).replace_strict(CODE, default=None).cast(pl.Int8).alias("ref_g"),
                       pl.col("alleles").str.extract(r'^\["([ACGT])","([ACGT])"\]$', 2).replace_strict(CODE, default=None).cast(pl.Int8).alias("alt_g"))
         .drop_nulls(["ref_g", "alt_g"]).select("pos", "ref_g", "alt_g", "worst_csq").unique(["pos", "ref_g", "alt_g"]).collect(engine="streaming"))
    e = e.join(b, on=["pos", "ref_g", "alt_g"], how="left").with_columns(pl.lit(c % 2).alias("fold"), cls7)
    rows.append(e.select("fold", "cls", "worst_csq", "single", "dbin", "cls7", "tcls", "ea", "eb", "phat_c11", "phat_c11dn_fine", "phat_c11nx", "m_ho", "phat_c11q", "phat_v4q", "dl_v1", "dl_v5"))
R = pl.concat(rows)
grp = {"syn": (R["cls"] == 1).to_numpy(), "mis": (R["cls"] == 2).to_numpy(), "LoF": ((R["cls"] == 3) & R["worst_csq"].is_in(canon)).to_numpy()}
fo = R["fold"].to_numpy()
db, k7, tc = R["dbin"].to_numpy(), R["cls7"].to_numpy(), R["tcls"].to_numpy().astype(int)
y = R["single"].cast(pl.Float64).to_numpy()
tq = {b: np.where(fo == 0, th[b][1][tc], th[b][0][tc]) for b in BASES}   # held out: fold f scored by params of fold 1 - f
base_m = {"C11": np.exp(R["ea"].cast(pl.Float64).to_numpy())}
off5 = {f: {} for f in (0, 1)}
for r in pl.read_csv("work/v1fine_c11dn/offsets.tsv", separator="\t").iter_rows(named=True):
    if r["set"] in (0, 1):
        off5[r["set"]][(r["dbin"], r["cls7"])] = r["off"]
mho = R["m_ho"].to_numpy()
near = (db >= 1) & (db <= 5)
o5 = np.array([off5[1 - f].get((d_, k_), 0.0) if n_ else 0.0 for f, d_, k_, n_ in zip(fo, db, k7, near)])
base_m["C11dn"] = np.where(near, mho / np.exp(o5), np.nan)
ph0 = {"C11": R["phat_c11"].cast(pl.Float64).to_numpy(), "C11dn": R["phat_c11nx"].cast(pl.Float64).to_numpy()}
sig = {"C11": 1 / (1 + np.exp(-R["eb"].cast(pl.Float64).to_numpy())), "C11dn": ph0["C11dn"] / g_(base_m["C11dn"], tq["C11dn"])}
assert np.isfinite(sig["C11"]).all() and np.isfinite(sig["C11dn"][near]).all()
chk2 = float(np.max(np.abs(sig["C11"] * g_(base_m["C11"], tq["C11"]) - ph0["C11"])))
assert chk2 < 1e-4, chk2


def caps(base, off):
    if off is None:
        ph = ph0[base]
    else:
        x = np.array([off[1 - f].get(d_ * 10 + k_, 0.0) if n_ else 0.0 for f, d_, k_, n_ in zip(fo, db, k7, near)])
        ph = np.where(near, sig[base] * g_(base_m[base] * np.exp(x), tq[base]), ph0[base])
    out = {gname: float((y[mk] - ph[mk]).mean()) for gname, mk in grp.items()}
    return out["syn"], out["mis"] - out["syn"], out["LoF"] - out["syn"]


v5syn = pl.read_csv("work/v1fine_c11dn/caps.tsv", separator="\t").filter(pl.col("group") == "syn")["caps_hyb"][0]  # q33_caps.py, V5 per-SNV phats
chk3 = abs(caps("C11dn", offsets("C11dn", "fine", None))[0] - v5syn)
assert chk3 < 1e-5, chk3
off_c11 = offsets("C11", "fine", None)
xo = np.array([off_c11[1 - f].get(d_ * 10 + k_, 0.0) if n_ else 0.0 for f, d_, k_, n_ in zip(fo, db, k7, near)])
chk4 = float(np.max(np.abs(np.where(near, sig["C11"] * g_(base_m["C11"] * np.exp(xo), tq["C11"]), ph0["C11"])
                           - R["phat_c11dn_fine"].cast(pl.Float64).to_numpy())))
assert chk4 < 1e-4, chk4
# Island cgi6 levels refitted on all N1 island SNVs (V1 / V5 levels equal C11 / V4's: N1 has no dbin 1-5 rows).
# The checks above are on the original levels.
ph0 = {"C11": R["phat_c11q"].cast(pl.Float64).to_numpy(), "C11dn": R["phat_v4q"].cast(pl.Float64).to_numpy()}
sig = {"C11": 1 / (1 + np.exp(-(R["eb"].cast(pl.Float64).to_numpy() + R["dl_v1"].to_numpy()))),
       "C11dn": 1 / (1 + np.exp(-(np.log(sig["C11dn"] / (1 - sig["C11dn"])) + R["dl_v5"].to_numpy())))}
L += ["### CAPS (ie == 2, held out) under each offset table", "",
      "Per-SNV phat rebuilt from the exported predictors (C11) or from V5's m with V5's offsets removed (C11dn); all-cohort rows",
      f"reproduce V5 syn CAPS within {chk3:.1e} and V1 fine per-SNV phat within {chk4:.1e}. Leave-one-out tables differ by study, so they have no single CAPS row; the",
      "deCODE + MSSNG row shows the effect of the anchor choice. Since 2026-12-20 with the q50 refitted island levels (C11 / V4 levels",
      "for every row; the offsets act only outside N1).", "",
      "| base | offsets | syn | mis - syn | LoF - syn |", "|---|---|---|---|---|"]
caps_rows = []
for base in BASES:
    for lab, gs in (("none", "x"), ("all cohorts", None), ("deCODE + MSSNG", ["deCODE", "MSSNG"]), ("all but SSC + GoNL", ["deCODE", "MSSNG", "other"])):
        r = caps(base, None if gs == "x" else offsets(base, "fine", gs))
        caps_rows.append((base, lab) + r)
        L.append(f"| {base} | {lab} | {r[0]:+.4f} | {r[1]:+.4f} | {r[2]:+.4f} |")
pl.DataFrame(caps_rows, schema=["base", "offsets", "syn", "mis_syn", "lof_syn"], orient="row").write_csv("work/anchor/caps_by_offsets.tsv", separator="\t")
L.append("")

# (3)
REG3 = [("CDS", pl.col("reg10") == 1), ("5' UTR", pl.col("reg10") == 2), ("3' UTR", pl.col("reg10") == 3), ("other exon", pl.col("reg10") == 5),
        ("lncRNA exon", pl.col("reg10") == 4)] + [(f"intronic {DB[b]}", pl.col("reg10").is_between(7, 10) & (pl.col("dbin") == b)) for b in (2, 3, 4, 5)] + \
       [("intronic 501-1000", pl.col("reg10").is_between(7, 10) & (pl.col("dbin") == 6)), ("intergenic", pl.col("reg10") == 0)]
rows3 = []
L += ["## 3. De novo O/E by study and region, V0 (C11) and V5", "",
      "Intronic bins: reg10 intronic rows by distance to the nearest exon. O/E (Poisson SE); de novo count in brackets.", ""]
for lab, (base, off) in (("V0", ("C11", None)), ("V5", ("C11dn", "V5"))):
    k = held(base, offsets(base, "fine", None) if off else None, "fine")
    L += [f"### {lab}", "", "| region | " + " | ".join(GROUPS[:5]) + " |", "|---|" + "---|" * 5]
    for rn, w in REG3:
        s = study_oe(k, w)
        rows3 += [(lab, rn, g, *s[g]) for g in GROUPS[:5]]
        L.append(f"| {rn} | " + " | ".join(f"{s[g][1]:.3f} ({s[g][2]:.3f}) [{s[g][0]:,}]" for g in GROUPS[:5]) + " |")
    L.append("")
pl.DataFrame(rows3, schema=["model", "region", "study", "O", "oe", "se"], orient="row").write_csv("work/anchor/study_region_oe.tsv", separator="\t")
open("notes/exon_anchor_checks.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
