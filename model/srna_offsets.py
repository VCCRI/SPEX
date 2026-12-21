#!/usr/bin/env python3
"""Small RNA gene de novo offset on top of V1ss.

  srna_offsets.py CHROM          work/q45/tot_chrN.parquet (all rows by fold x cell: n, O, m sums under V1ss_f0, V1ss_f1 and
                                 V1ssrel_f{1 - chrom % 2}) and work/q45/rows_chrN.parquet (rows in the 4 cells: layer A / B / theta
                                 per param set, for refitting and patching)
  srna_offsets.py report         work/q45/offsets.tsv, notes/small_rna_offset_q45.md
  srna_offsets.py patch CHROM    adds the offsets to m_ho/phat_ho (set 1 - chrom % 2) and m_rel/phat_rel (set 2) of the cell rows
                                 in work/v1ss/all_chrN, obs_chrN and aou_chrN (chr20-22); other rows are copied unchanged

Cells: T = GtRNAdb hg38 high-confidence tRNA genes (chr1-22), S = 41 named snRNA / Pol III genes (GENCODE v49), each body and
flank 1-100 bp either side; 1 T body, 2 T flank, 3 S body, 4 S flank, 0 elsewhere. Body before flank, then T before S.
Coordinates of both tables are 1-based inclusive, as pos. Offset log((O + 20) / (Es + 20)), Es = m summed over the cell x
(de novos / m) over the whole fold, as the exon-distance offsets (dnm_offsets.py): set t from fold t's de novos under V1ss_f{t}
in-sample, set 2 from all de novos under the cross-fitted V1ssrel rates.
Patch writes all three .tmp files and checks them before replacing any; it fails if a file is already patched (old values differ).
work/export_v1ss (phat_v1ss, caps sums) is left at V1ss without the offset: the paper tables are built from it.
"""
import json
import os
import sys

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

os.chdir(os.path.dirname(os.path.abspath(__file__)))
K = 20
TRNA = "/g/data/jb96/steve/CAPS_extensions_2026/verifier/data/trna/hg38-tRNAs-confidence-set.out"
SRNA = "data/smallrna/pol3_snrna_genes_gencode49.tsv"
CELL = ["none", "tRNA body", "tRNA flank", "snRNA/Pol III body", "snRNA/Pol III flank"]
PSET = {"f0": "V1ss0_f0", "f1": "V1ss0_f1"}   # pre-offset params (V1ss_f* carry the srna offset once make_v1ss_srna_params.py has run)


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


def lin(df, w, b):
    out = np.full(df.height, float(b))
    for f, v in w.items():
        out += np.asarray(v)[df[f].to_numpy().astype(np.int64)]
    return out


def probs(ea, eb, th):
    """m, P(observed), phat as apply_eval.predict (same clamps; ea, eb already clipped)."""
    m = np.exp(ea)
    l1p = np.log1p(m * th)
    pobs = -np.expm1(-l1p / th)
    return m, pobs, np.exp(-np.logaddexp(0, -eb) + ea - (1 / th + 1) * l1p) / pobs


if sys.argv[1] == "report":
    K = int(sys.argv[2]) if len(sys.argv) > 2 else K   # K other than 20: sensitivity outside the default setting, suffixed outputs
    SFX = "" if K == 20 else f"_K{K}"
    from scipy.stats import chi2
    RG = ["intergenic", "CDS", "5' UTR", "3' UTR", "lncRNA exon", "other exon", "promoter", "intronic <= 200", "intronic 201-1000",
          "intronic 1001-5000", "intronic > 5000"]
    CLS = ["other", "synonymous", "missense", "LoF/other coding", "non-coding exon", "intronic"]
    ch = range(1, 23)
    T = pl.concat([pl.read_parquet(f"work/q45/tot_chr{i}.parquet") for i in ch]).group_by("fold", "cell").agg(pl.all().sum())
    R = pl.concat([pl.read_parquet(f"work/q45/rows_chr{i}.parquet").with_columns(pl.lit(i, pl.Int8).alias("chrom"))
                   for i in ch if pq.ParquetFile(f"work/q45/rows_chr{i}.parquet").metadata.num_rows])
    tot = T.group_by("fold").agg(pl.col("O", "m_f0", "m_f1", "m_rel").sum()).sort("fold")
    scale = {(x, f): tot["O"][f] / tot[f"m_{x}"][f] for x in ("f0", "f1", "rel") for f in (0, 1)}
    cs = {(f, cl): r for f in (0, 1) for cl in range(5) for r in T.filter((pl.col("fold") == f) & (pl.col("cell") == cl)).iter_rows(named=True)}
    off = []
    for cl in range(1, 5):
        for s in (0, 1):
            O, E = cs[s, cl]["O"], cs[s, cl][f"m_f{s}"] * scale[f"f{s}", s]
            off.append((s, cl, O, E))
        O = sum(cs[f, cl]["O"] for f in (0, 1))
        E = sum(cs[f, cl]["m_rel"] * scale["rel", f] for f in (0, 1))
        off.append((2, cl, O, E))
    offs = pl.DataFrame(off, schema=["set", "cell", "O", "Es"], orient="row").with_columns(
        ((pl.col("O") + K) / (pl.col("Es") + K)).log().alias("off")).sort("set", "cell")
    offs.write_csv(f"work/q45/offsets{SFX}.tsv", separator="\t")
    ot = {s: np.r_[0.0, offs.filter(pl.col("set") == s)["off"].to_numpy()] for s in (0, 1, 2)}

    def ci(O, E):
        return (chi2.ppf(0.025, 2 * O) / 2 / E if O else 0.0), chi2.ppf(0.975, 2 * O + 2) / 2 / E

    L = ["# q45 small RNA gene de novo offset on V1ss: fit and frozen checks", "",
         "Spec and predictions: notes/small_rna_offset_frozen.md (frozen 2026-12-19 before the fit). Script srna_offsets.py.", "",
         f"## Offsets log((O + {K}) / (Es + {K}))", "", "| cell | set | O | Es | off | exp(off) |", "|---|---|---|---|---|---|"]
    for r in offs.sort("cell", "set").iter_rows(named=True):
        L.append(f"| {CELL[r['cell']]} | {['fold 0', 'fold 1', 'release'][r['set']]} | {r['O']} | {r['Es']:.2f} | {r['off']:.3f} | {np.exp(r['off']):.2f} |")

    L += ["", "## 1. Held-out de novo O/E (fold h scored by V1ss_f{1-h}, offsets of set 1-h; folds pooled; 95% exact Poisson CI)", "",
          "| cell | sites | O | E before | O/E before (CI) | E after | O/E after (CI) |", "|---|---|---|---|---|---|---|"]
    p1 = {}
    for cl in range(1, 5):
        O = sum(cs[h, cl]["O"] for h in (0, 1))
        Eb = sum(cs[h, cl][f"m_f{1 - h}"] * scale[f"f{1 - h}", h] for h in (0, 1))
        Ea = sum(cs[h, cl][f"m_f{1 - h}"] * scale[f"f{1 - h}", h] * np.exp(ot[1 - h][cl]) for h in (0, 1))
        n = sum(cs[h, cl]["n"] for h in (0, 1))
        b, a = ci(O, Eb), ci(O, Ea)
        p1[cl] = (O / Eb, a)
        L.append(f"| {CELL[cl]} | {n:,} | {O} | {Eb:.2f} | {O / Eb:.2f} ({b[0]:.2f}-{b[1]:.2f}) | {Ea:.2f} | {O / Ea:.2f} ({a[0]:.2f}-{a[1]:.2f}) |")
    ok1 = all(p1[cl][0] > 3 for cl in (1, 3)) and all(p1[cl][1][0] <= 1 <= p1[cl][1][1] for cl in range(1, 5))
    L += ["", f"Prediction 1 (before > 3 in both body cells; after, CI contains 1 in all 4): {'held' if ok1 else 'FAILED'}."]

    cl = R["cell"].to_numpy()
    fo = R["fold"].to_numpy()
    t = 1 - fo
    ea, eb, th = (np.where(t == 0, R[f"{x}_f0"].to_numpy(), R[f"{x}_f1"].to_numpy()) for x in ("ea", "eb", "th"))
    o_ho = np.where(t == 0, ot[0][cl], ot[1][cl])
    _, pob, phb = probs(ea, eb, th)
    _, poa, pha = probs(np.clip(ea + o_ho, -30, 15), eb, th)
    R = R.with_columns(pl.Series("pobs_b", pob), pl.Series("pobs_a", poa), pl.Series("phat_b", phb), pl.Series("phat_a", pha))
    obs = R.filter(pl.col("outcome") > 0)
    alt = pl.concat([obs.filter(pl.col("chrom") == i).join(pl.read_parquet(f"work/export_v1ss/chr{i}.parquet", columns=["pos", "alt_g", "ie", "cls", "phat_v1ss"]),
                                                           on=["pos", "alt_g"], how="left") for i in obs["chrom"].unique().sort()])
    assert alt["ie"].null_count() == 0 and alt.height == obs.height
    d = float((alt["phat_v1ss"] - alt["phat_b"]).abs().max())
    assert d < 1e-5, d

    L += ["", "## 2. gnomAD observed / Layer A expected observed (sum P(observed), held-out params)", "",
          "| cell | sites | observed | expected before | ratio before | expected after | ratio after |", "|---|---|---|---|---|---|---|"]
    g = R.group_by("cell").agg(pl.len().alias("n"), (pl.col("outcome") > 0).sum().alias("o"), pl.col("pobs_b").sum(), pl.col("pobs_a").sum()).sort("cell")
    tw = 0
    rb = {}
    for r in g.iter_rows(named=True):
        b, a = r["o"] / r["pobs_b"], r["o"] / r["pobs_a"]
        tw += abs(np.log(a)) < abs(np.log(b))
        rb[r["cell"]] = a
        L.append(f"| {CELL[r['cell']]} | {r['n']:,} | {r['o']:,} | {r['pobs_b']:.0f} | {b:.3f} | {r['pobs_a']:.0f} | {a:.3f} |")
    ok2 = tw >= 3 and all(0.8 <= rb[c_] <= 1.25 for c_ in (1, 3))
    L += ["", f"Prediction 2 (toward 1 in >= 3 of 4 cells, {tw} did; both body cells within 0.8-1.25 after): {'held' if ok2 else 'FAILED'}."]

    L += ["", "## 3. CAPS (singleton - phat) on observed ie == 2 SNVs, held-out phat", "",
          "| cell | n | CAPS before | CAPS after | SE |", "|---|---|---|---|---|"]
    k2 = alt.filter(pl.col("ie") == 2)
    g = k2.group_by("cell").agg(pl.len().alias("n"), (pl.col("outcome") == 1).mean().alias("s"), pl.col("phat_b").mean(), pl.col("phat_a").mean(),
                                (pl.col("phat_b") * (1 - pl.col("phat_b"))).sum().sqrt().alias("se")).sort("cell")
    up = 0
    for r in g.iter_rows(named=True):
        up += r["phat_a"] < r["phat_b"]
        L.append(f"| {CELL[r['cell']]} | {r['n']:,} | {r['s'] - r['phat_b']:.4f} | {r['s'] - r['phat_a']:.4f} | {r['se'] / r['n']:.4f} |")
    ok3 = up == 4 and g.height == 4
    L += ["", f"Prediction 3 (CAPS rises in all 4 cells, {up} did): {'held' if ok3 else 'FAILED'}."]

    L += ["", "## 4. Effect on paper numbers (held-out V1ss, ie == 2 observed SNVs by export class; de novo E by reg10)", "",
          "CAPS of a class changes by -sum(delta phat) / n of the class (paper tables are on all ie == 2 SNVs of the class).", "",
          "| class | n1 | n class | n patched | delta CAPS |", "|---|---|---|---|---|"]
    cc = pl.concat([pl.read_parquet(f"work/export_v1ss/caps_chr{i}.parquet") for i in ch]).filter(pl.col("ie") == 2).group_by("cls", "n1").agg(pl.col("n").sum())
    dd = k2.group_by("cls", "n1").agg(pl.len().alias("k"), (pl.col("phat_a") - pl.col("phat_b")).sum().alias("dp"))
    mx = 0.0
    for r in cc.join(dd, on=["cls", "n1"], how="left").fill_null(0).sort("cls", "n1").iter_rows(named=True):
        dc = -r["dp"] / r["n"]
        mx = max(mx, abs(dc))
        L.append(f"| {CLS[r['cls']]} | {r['n1']} | {r['n']:,} | {r['k']:,} | {dc:.1e} |")
    q = pl.concat([pl.read_parquet(f"work/q41/cells_chr{i}.parquet") for i in ch]).group_by("reg10").agg(pl.col("E_v1ss").sum(), pl.col("O").sum())
    de = R.with_columns(pl.Series("dm", np.exp(ea) * (np.exp(o_ho) - 1))).group_by("reg10").agg(pl.col("dm").sum())
    L += ["", "De novo expectation (held-out V1ss m, as work/q41/cells) by region: relative change of E from the offsets.", "",
          "| region | E (m sum) | delta E | relative |", "|---|---|---|---|"]
    for r in q.join(de, on="reg10", how="left").fill_null(0).sort("reg10").iter_rows(named=True):
        L.append(f"| {RG[r['reg10']]} | {r['E_v1ss']:.4g} | {r['dm']:.3g} | {r['dm'] / r['E_v1ss']:.1e} |")
    L.append(f"| all | {q['E_v1ss'].sum():.4g} | {de['dm'].sum():.3g} | {de['dm'].sum() / q['E_v1ss'].sum():.1e} |")
    L += ["", f"Largest |delta CAPS| over classes: {mx:.1e}."]
    open(f"notes/small_rna_offset_q45{SFX}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit()

if sys.argv[1] == "patch":
    chrom = int(sys.argv[2])
    c = f"chr{chrom}"
    t = 1 - chrom % 2
    offs = pl.read_csv("work/q45/offsets.tsv", separator="\t")
    otab = {s: np.r_[0.0, offs.filter(pl.col("set") == s).sort("cell")["off"].to_numpy()] for s in (0, 1, 2)}
    r = pl.read_parquet(f"work/q45/rows_{c}.parquet")
    if r.height == 0:
        print(c, "no cell rows, nothing to patch")
        sys.exit()
    r = r.sort("pos", "alt_g")
    cl = r["cell"].to_numpy()
    new, old = {}, {}
    for nm, s, ps in (("ho", t, f"f{t}"), ("rel", 2, "rel")):
        ea, eb, th = (r[f"{x}_{ps}"].to_numpy() for x in ("ea", "eb", "th"))
        old[nm] = probs(ea, eb, th)
        new[nm] = probs(np.clip(ea + otab[s][cl], -30, 15), eb, th)
    key = r["pos"].to_numpy().astype(np.int64) * 4 + r["alt_g"].to_numpy()
    assert (np.diff(key) > 0).all()

    def patch(path):
        pf = pq.ParquetFile(path)
        tmp = path + ".tmp"
        wr, hit, dmax = None, 0, 0.0
        for b in pf.iter_batches(batch_size=5_000_000):
            d = {n: b.column(n).to_numpy() for n in b.schema.names if n in {"pos", "alt_g", "alt"} | {f"{x}_{nm}" for x in ("m", "phat") for nm in ("ho", "rel")}}
            alt = d["alt_g"] if "alt_g" in d else np.searchsorted(np.array(["A", "C", "G", "T"]), b.column("alt").to_numpy(zero_copy_only=False))
            k = d["pos"].astype(np.int64) * 4 + alt
            i = np.minimum(np.searchsorted(key, k), len(key) - 1)
            sel = np.flatnonzero(key[i] == k)
            if len(sel) == 0:
                tb = pa.Table.from_batches([b])
            else:
                j = i[sel]
                cols = {}
                for nm in ("ho", "rel"):
                    for x, q in (("m", 0), ("phat", 2)):
                        col = f"{x}_{nm}"
                        if col not in d:
                            continue
                        v = d[col].copy()
                        dmax = max(dmax, float(np.max(np.abs(v[sel] - old[nm][q][j]) / (old[nm][q][j] if x == "m" else 1))))
                        v[sel] = new[nm][q][j].astype(np.float32)
                        cols[col] = pa.array(v)
                tb = pa.table({n: cols.get(n, b.column(n)) for n in b.schema.names})
                hit += len(sel)
            if wr is None:
                wr = pq.ParquetWriter(tmp, tb.schema, compression="zstd")
            wr.write_table(tb)
        wr.close()
        assert dmax < 1e-5, (path, dmax)
        return hit, dmax

    h = patch(f"work/v1ss/all_{c}.parquet")
    assert h[0] == r.height, (h, r.height)
    ho = patch(f"work/v1ss/obs_{c}.parquet")
    assert ho[0] == int((r["outcome"] > 0).sum()), ho
    msg = [c, "all", h, "obs", ho]
    if os.path.exists(f"work/v1ss/aou_{c}.parquet"):
        ha = patch(f"work/v1ss/aou_{c}.parquet")
        assert ha[0] == r.height, ha
        msg += ["aou", ha]
    for f in ("all", "obs", "aou"):
        if os.path.exists(f"work/v1ss/{f}_{c}.parquet.tmp"):
            os.replace(f"work/v1ss/{f}_{c}.parquet.tmp", f"work/v1ss/{f}_{c}.parquet")
    print(*msg, "(rows patched, max |old - file|)", flush=True)
    sys.exit()

import build_featr
import features_x
import score_imaps
from build_sites import read_chrom

chrom = int(sys.argv[1])
c = f"chr{chrom}"
held = chrom % 2
par = {nm: json.load(open(f"work/fit/{m}/params.json")) for nm, m in PSET.items()}
par["rel"] = json.load(open(f"work/fit/V1ssrel0_f{1 - held}/params.json"))
for nm, p in par.items():
    assert (p["train"]["col"], p["train"]["val"]) == ("fold", 1 - held if nm == "rel" else int(nm[1])), nm

fp = f"work/feat11ss/{c}.parquet"
pf = pq.ParquetFile(fp)
need = {"tcls", "reg10"} | {k for p in par.values() for k in set(p["A"]) | set(p["B"]) | {p["spec"]["theta_class"]}}
xcols = sorted(need - set(pf.schema_arrow.names))
cols = sorted((need - set(xcols)) | {"pos", "sub6", "ctx7", "outcome", "dnm", "fold", "n1"})
side = features_x.AlignedSide(features_x.side_path(fp), xcols, 5_000_000)
seq = read_chrom(c)

tots, rows, n = [], [], 0
for batch in pf.iter_batches(batch_size=5_000_000, columns=cols):
    df = features_x.attach(pl.from_arrow(batch), side.take(batch.num_rows), xcols)
    n += df.height
    cl = cells(c, df["pos"].to_numpy().astype(np.int64))
    df = df.with_columns(pl.Series("cell", cl))
    k = cl > 0
    sub = df.filter(pl.Series(k))
    ex = {}
    if sub.height:
        _, alt = score_imaps.unfold(sub, seq)
        ex = {"alt_g": alt.astype(np.int8)}
    ms = {}
    for nm, p in par.items():
        ea = np.clip(lin(df, p["A"], p["a0"]), -30, 15)
        ms[f"m_{nm}"] = np.exp(ea)
        if sub.height:
            ex[f"ea_{nm}"] = ea[k]
            ex[f"eb_{nm}"] = np.clip(lin(sub, p["B"], p["b0"]), -20, 20)
            ex[f"th_{nm}"] = np.exp(np.clip(np.log(np.asarray(p["theta"])), -12, 6))[sub[p["spec"]["theta_class"]].to_numpy().astype(np.int64)]
    tots.append(df.select("fold", "cell", "dnm").with_columns(*[pl.Series(a, v) for a, v in ms.items()]).group_by("fold", "cell").agg(
        pl.len().alias("n"), pl.col("dnm").cast(pl.Int64).sum().alias("O"), *[pl.col(a).sum() for a in ms]))
    if sub.height:
        rows.append(sub.select(pl.col("pos").cast(pl.Int32), "cell", pl.col("fold").cast(pl.Int8), pl.col("sub6").cast(pl.Int8),
                               pl.col("tcls").cast(pl.Int8), pl.col("reg10").cast(pl.Int8), pl.col("n1").cast(pl.Int8),
                               pl.col("outcome").cast(pl.Int8), pl.col("dnm").cast(pl.Int8)).with_columns(*[pl.Series(a, v) for a, v in ex.items()]))
side.finish()
assert n == pf.metadata.num_rows
os.makedirs("work/q45", exist_ok=True)
pl.concat(tots).group_by("fold", "cell").agg(pl.all().sum()).sort("fold", "cell").write_parquet(f"work/q45/tot_{c}.parquet")
r = pl.concat(rows) if rows else pl.DataFrame()
r.write_parquet(f"work/q45/rows_{c}.parquet")
print(c, n, "rows,", r.height, "in cells", flush=True)
