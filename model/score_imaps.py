#!/usr/bin/env python3
"""Score imaps_exact's final model (phat_v2, k7dhax+acc) on our held-out rows.

  score_imaps.py --chrom N --held-val v [--phat-dir DIR] [--insample] [--name NAME] [--ours C3=work/fit/C3_f0/params.json ...]
                 [--feat work/feat] [--out work/eval] [--slice 20000000] [--max-rows K]

imaps_exact gives phat only for SNVs observed in gnomAD v4.1 genomes (one row per chrom, pos, ref_g, alt_g; genomic alleles), so only
our observed rows (outcome > 0) can be scored: sets phat (N1 observed) and n2 (N2 observed synonymous). No pvar, no dnm, no
three-outcome likelihood: ll files have n3 = 0 and ll3 = 0.0 (gbm.py convention); nobs / llobs as apply_eval. phat clipped to
[1e-7, 1 - 1e-7] (imaps_exact's range is ~0.02-0.72, so the clip does not bind).

Join: our ctx7 is folded (pyrimidine centre); genomic ref is read from GRCh38 (build_sites.read_chrom), the row is unfolded
(ref G/A -> complement of centre and alt), and matched to imaps_exact on (pos, alt_g) with ref_g checked. Rows of the held fold that
are observed and in N1 or N2 but have no imaps phat are counted (meta_chr{N}.json, stdout) and EXCLUDED from every output of this
script, for IMAPS and for each --ours model alike, so all models here are scored on identical rows (evaluate.py compare checks nobs).

Outputs under --out:
  <NAME>/agg_chr{N}.parquet, ll_chr{N}.parquet, meta_chr{N}.json     imaps_exact phat
  <M>_imapsrows/agg_chr{N}.parquet, ll_chr{N}.parquet               our model M (apply_eval.predict) on the same matched rows
Specs: apply_eval.SPECS plus imaps_exact's own held-out strata (IE_SPECS below; ie_* columns come from imaps_exact's per-SNV table,
so they exist for matched rows only). Use evaluate.py summary --model <NAME> / --model C3_imapsrows, and evaluate.py compare
--a C3_imapsrows --b <NAME> for llobs on the same N1 observed sites.

In-sample guard: --phat-dir's fit config (config.json in the dir, its parent, or ../fit/) lists the training chromosomes. If --chrom
is among them the phat is in-sample: the script refuses unless --insample is given, and the default name becomes IMAPS_ins
(IMAPS is reserved for held-out fits from imaps_foldfit.py). Default --phat-dir is imaps_exact's released, all-autosome fit.
"""
import argparse
import json
import os
import sys

import numpy as np
import polars as pl
import pyarrow.parquet as pq

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import apply_eval  # noqa: E402

IE_FINAL = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/run/phat_v2/rec/apply_avg"
IE_PASS = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact/run/caps2_data"   # caps2_gnomad41_chr{N}: pass = imaps_exact fit filters
CLIP = 1e-7
MIN_MATCH = 0.99   # exit non-zero below this match rate (outputs and meta still written)
# imaps_exact's neutral held-out schemes (ie_backoff.py STRAT), rebuilt from its per-SNV columns + ours:
#   cells = region x state x testis TPM (4) x change group; dist = region x exon distance x change group x TPM (2);
#   meth = region x change group x CpG island x BED level (only the CpG-ti cells are imaps_exact's 'meth'); access = region x DNase x
#   H3K9me3 x change group; chg = region x change (CpG ti by BED level). region: 0 = no gene (state none), 1 = in a gene.
#   Added: ie_lvl (back-off level that set the value) and ie_pass (imaps_exact's fit filters: not LCR, coverage 25-42, ref = ancestral,
#   no N within +-5; its calibration claims hold for pass rows only).
#   These approximate imaps_exact's strata (region from state, not its ig25 / deep-intronic flags; ie_tpm4 = its tl, 0 for intergenic
#   AND multi-gene; ie_tpm2 = 0 / <1 / >=1), so they are not comparable with its published held-out RMS. evaluate.py summary counts
#   ie_* specs in n_fail (small ie_lvl / ie_pass cells): read the ie_* specs separately.
IE_SPECS = [["ie_region", "ie_state", "ie_tpm4", "ie_cg"], ["ie_region", "ie_dist", "ie_cg", "ie_tpm2"],
            ["ie_region", "ie_cg", "ie_isl", "ie_mbed"], ["ie_region", "ie_dnase", "ie_h3k9", "ie_cg"], ["ie_region", "ie_chg7"],
            ["ie_lvl"], ["ie_pass"], ["ie_pass", "ie_cg"]]
STATE = {"none": 0, "coding": 1, "template": 2, "unstranded": 3}   # unstranded = imaps_exact's 'multi-gene' (>= 2 genes)
MBED = {"N": 0, "L": 1, "M": 2, "H": 3}
BASE = {"A": 0, "C": 1, "G": 2, "T": 3}
OTHERS = np.array([[0, 2, 3], [0, 1, 2]])   # folded alt index -> base code, for centre C (A,G,T) and T (A,C,G)


def fit_chroms(phat_dir):
    up = os.path.dirname(os.path.abspath(phat_dir))   # imaps_exact: <run>/apply_avg + <run>/fit; imaps_foldfit.py: <fit>/apply
    for p in (os.path.join(phat_dir, "config.json"), os.path.join(up, "config.json"), os.path.join(up, "fit", "config.json")):
        if os.path.exists(p):
            return [int(c) for c in json.load(open(p))["chroms"]], p
    raise SystemExit(f"no fit config.json found for {phat_dir}; cannot tell in-sample from held-out")


def load_imaps(phat_dir, chrom):
    t = pl.read_parquet(os.path.join(phat_dir, f"phat_v2_chr{chrom}.parquet"),
                        columns=["pos", "ref_g", "alt_g", "phat_v2", "lvl", "state", "tl", "db_raw", "mbed"])
    t = t.with_columns(pl.col("ref_g").replace_strict(BASE, default=4, return_dtype=pl.Int8).alias("ref_c"),
                       pl.col("alt_g").replace_strict(BASE, default=4, return_dtype=pl.Int8).alias("alt_c"))
    t = t.select((pl.col("pos").cast(pl.Int64) * 4 + pl.col("alt_c")).alias("key"), "ref_c", "phat_v2",
                 pl.col("lvl").cast(pl.Int16).alias("ie_lvl"), pl.col("state").replace_strict(STATE, return_dtype=pl.Int16).alias("ie_state"),
                 pl.col("tl").cast(pl.Int16).alias("ie_tpm4"), pl.col("db_raw").cast(pl.Int16).alias("ie_dist"),
                 pl.col("mbed").replace_strict(MBED, return_dtype=pl.Int16).alias("ie_mbed"))
    if t["key"].is_duplicated().any():
        raise SystemExit(f"duplicate (pos, alt) keys in imaps_exact chr{chrom}")
    q = pl.read_parquet(os.path.join(IE_PASS, f"caps2_gnomad41_chr{chrom}.parquet"), columns=["pos", "alt", "pass"])
    q = q.select((pl.col("pos").cast(pl.Int64) * 4 + pl.col("alt").replace_strict(BASE, default=4, return_dtype=pl.Int8)).alias("key"),
                 pl.col("pass").cast(pl.Int16).alias("ie_pass"))
    n0 = t.height
    t = t.join(q, on="key", how="left")
    if t.height != n0 or t["ie_pass"].null_count():
        raise SystemExit(f"fit-filter flags do not cover imaps_exact chr{chrom} ({t['ie_pass'].null_count()} missing)")
    return t


def unfold(df, seq):
    """genomic ref / alt codes (A0 C1 G2 T3) of folded rows; checks the folded centre against GRCh38."""
    ctx = df["ctx7"].to_numpy().astype(np.int64)
    centre = (ctx // 3) % 2                     # 0 C, 1 T
    falt = OTHERS[centre, ctx % 3]
    fc = np.where(centre == 0, 1, 3)
    g = seq[df["pos"].to_numpy().astype(np.int64) - 1].astype(np.int64)
    flip = (g == 0) | (g == 2)
    bad = np.where(flip, 3 - g, g) != fc
    if bad.any():
        raise SystemExit(f"{int(bad.sum())} rows whose folded centre disagrees with GRCh38")
    return np.where(flip, 3 - fc, fc), np.where(flip, 3 - falt, falt)


def add_ie_cols(m):
    sub6 = pl.col("sub6")
    cg = pl.when(pl.col("tcls") == 0).then(0).when(sub6 == 4).then(1).otherwise(2)   # CpG ti / A>G pair (folded T>C) / other
    return m.with_columns(
        (pl.col("ie_state") > 0).cast(pl.Int16).alias("ie_region"), cg.cast(pl.Int16).alias("ie_cg"),
        pl.when(pl.col("ie_tpm4") == 0).then(0).when(pl.col("ie_tpm4") == 1).then(1).otherwise(2).cast(pl.Int16).alias("ie_tpm2"),
        (pl.col("cgi6") // 12).cast(pl.Int16).alias("ie_isl"), (pl.col("dnase6") // 6).cast(pl.Int16).alias("ie_dnase"),
        (pl.col("h3k9_6") // 6).cast(pl.Int16).alias("ie_h3k9"),
        pl.when(pl.col("tcls") == 0).then(6 + pl.col("ie_mbed")).otherwise(sub6).cast(pl.Int16).alias("ie_chg7"))


def agg_obs(df, ph):
    """apply_eval.aggregate on observed rows with phat only (standard + IE specs); keep sets phat and n2; zero the 3-outcome ll."""
    z = np.zeros(df.height)
    pr = {"phat": np.clip(ph, CLIP, 1 - CLIP), "pobs": np.full(df.height, 0.5), "m": np.ones(df.height), "lp0": z, "lp1": z, "lp2": z}
    saved = apply_eval.SPECS
    apply_eval.SPECS = saved + IE_SPECS
    try:
        agg, ll = apply_eval.aggregate(df, pr)
    finally:
        apply_eval.SPECS = saved
    agg = agg.filter(pl.col("set").is_in(["phat", "n2"]))
    return agg, ll.with_columns(pl.col("n3") * 0, pl.col("ll3") * 0.0)


def combine(aggs, lls):
    keys = ["set", "spec", "key", "fold", "block"]
    agg = pl.concat(aggs).group_by(keys).agg(pl.col("n").sum(), pl.col("O").sum(), pl.col("E").sum(), pl.col("V").sum())
    ll = pl.concat(lls).group_by(["fold", "block"]).agg(pl.col("n3").sum(), pl.col("ll3").sum(), pl.col("nobs").sum(),
                                                        pl.col("llobs").sum())
    return agg, ll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", type=int, required=True)
    ap.add_argument("--held-val", type=int, required=True, help="score only rows with fold == value (fold = chrom % 2)")
    ap.add_argument("--phat-dir", default=IE_FINAL, help="dir with phat_v2_chr{N}.parquet (imaps_exact's or imaps_foldfit.py's)")
    ap.add_argument("--insample", action="store_true", help="allow a phat fitted on this chromosome")
    ap.add_argument("--name", default=None, help="output model name (default IMAPS, or IMAPS_ins when in-sample)")
    ap.add_argument("--ours", action="append", default=[], metavar="M=PARAMS",
                    help="also score our model M (params.json not trained on --held-val) on the same matched rows -> <M>_imapsrows")
    ap.add_argument("--feat", default=os.path.join(D, "work", "feat"))
    ap.add_argument("--out", default=os.path.join(D, "work", "eval"))
    ap.add_argument("--slice", type=int, default=20_000_000)
    ap.add_argument("--max-rows", type=int, default=0, help="tests only: stop after this many feature-table rows")
    ap.add_argument("--pass-only", action="store_true",
                    help="score only rows passing imaps_exact's fit filters (ie_pass == 1); output names get suffix _pass")
    a = ap.parse_args()
    c = f"chr{a.chrom}"
    if a.chrom % 2 != a.held_val:
        raise SystemExit(f"{c} has fold {a.chrom % 2}, not {a.held_val}")
    train, cfg = fit_chroms(a.phat_dir)
    insample = a.chrom in train
    if insample and not a.insample:
        raise SystemExit(f"{a.phat_dir} was fitted on {c} ({cfg}); pass --insample to score it anyway")
    name = a.name or ("IMAPS_ins" if insample else "IMAPS")
    sfx = ("_pass" if a.pass_only else "") + ("_partial" if a.max_rows else "")   # --max-rows output never overwrites a full run
    ours = {}
    for o in a.ours:
        m, p = o.split("=", 1)
        par = json.load(open(p))
        tr = par.get("train")
        if not tr or tr.get("col") != "fold" or tr.get("val") == a.held_val:
            raise SystemExit(f"{m}: params trained on {tr}; refusing to score fold == {a.held_val}")
        ours[m] = par
    from build_sites import read_chrom
    seq = read_chrom(c)
    ie = load_imaps(a.phat_dir, a.chrom)
    pf = pq.ParquetFile(os.path.join(a.feat, f"{c}.parquet"))
    keep = sorted({k for s in apply_eval.SPECS for k in s} | {"pos", "ctx7", "fold", "block", "outcome", "n1", "n2", "dnm"}
                  | {f for par in ours.values() for f in list(par["A"]) + list(par["B"])}
                  | {par["spec"]["theta_class"] for par in ours.values() if par["spec"].get("theta_class")})
    keep = sorted(set(keep) | {"sub6"})
    xcols = sorted(set(keep) - set(pf.schema_arrow.names))   # side-table columns (features_x.py), e.g. anc, lcr, gtest6
    keep = [k for k in keep if k not in xcols]
    side = None
    if xcols:
        import features_x
        side = features_x.AlignedSide(features_x.side_path(os.path.join(a.feat, f"{c}.parquet")), xcols, a.slice)
    res = {name: ([], [])} | {f"{m}_imapsrows": ([], []) for m in ours}
    cnt = {"rows_read": 0, "held_rows": 0, "held_obs_n1": 0, "held_obs_n2": 0, "matched_n1": 0, "matched_n2": 0,
           "unmatched_n1": 0, "unmatched_n2": 0, "ref_mismatch": 0}
    for batch in pf.iter_batches(batch_size=a.slice, columns=keep):
        df = pl.from_arrow(batch)
        if side is not None:
            df = features_x.attach(df, side.take(df.height), xcols)
        cnt["rows_read"] += df.height
        df = df.filter(pl.col("fold") == a.held_val)
        cnt["held_rows"] += df.height
        df = df.filter((pl.col("outcome") > 0) & ((pl.col("n1") == 1) | (pl.col("n2") == 1)))
        if df.height:
            rc, ac = unfold(df, seq)
            df = df.with_columns(pl.Series("key", df["pos"].to_numpy().astype(np.int64) * 4 + ac), pl.Series("ref_g", rc.astype(np.int8)))
            m = df.join(ie, on="key", how="left", maintain_order="left")
            hit = m["phat_v2"].is_not_null()
            badref = hit & (m["ref_c"] != m["ref_g"])
            cnt["ref_mismatch"] += int(badref.sum())
            ok = hit & ~badref
            n1, n2 = m["n1"] == 1, m["n2"] == 1
            for s, msk in (("n1", n1), ("n2", n2)):
                cnt[f"held_obs_{s}"] += int(msk.sum())
                cnt[f"matched_{s}"] += int((msk & ok).sum())
                cnt[f"unmatched_{s}"] += int((msk & ~ok).sum())
            m = add_ie_cols(m.filter(ok))
            if a.pass_only:
                m = m.filter(pl.col("ie_pass") == 1)
            if m.height:
                g, ll = agg_obs(m, m["phat_v2"].to_numpy().astype(np.float64))
                res[name][0].append(g)
                res[name][1].append(ll)
                for mo, par in ours.items():
                    g, ll = agg_obs(m, apply_eval.predict(m, par)["phat"])
                    res[f"{mo}_imapsrows"][0].append(g)
                    res[f"{mo}_imapsrows"][1].append(ll)
        if a.max_rows and cnt["rows_read"] >= a.max_rows:
            break
    if side is not None and not a.max_rows:
        side.finish()
    if not res[name][0]:
        raise SystemExit(f"no matched observed N1/N2 rows with fold == {a.held_val} on {c}")
    for mo, (aggs, lls) in res.items():
        od = os.path.join(a.out, mo + sfx)
        os.makedirs(od, exist_ok=True)
        agg, ll = combine(aggs, lls)
        agg.write_parquet(os.path.join(od, f"agg_{c}.parquet"))
        ll.write_parquet(os.path.join(od, f"ll_{c}.parquet"))
        print(c, mo, "done", agg.height, "agg rows", "nobs", int(ll["nobs"].sum()), "llobs/site", round(float(ll["llobs"].sum() / ll["nobs"].sum()), 6))
    meta = {"chrom": a.chrom, "held_val": a.held_val, "phat_dir": os.path.abspath(a.phat_dir), "fit_config": cfg,
            "insample": insample, "name": name, "ours": dict(o.split("=", 1) for o in a.ours),
            "partial": bool(a.max_rows), "pass_only": a.pass_only, **cnt,
            "match_rate_n1": cnt["matched_n1"] / max(cnt["held_obs_n1"], 1), "match_rate_n2": cnt["matched_n2"] / max(cnt["held_obs_n2"], 1)}
    with open(os.path.join(a.out, name + sfx, f"meta_{c}.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({k: meta[k] for k in ("insample", "held_obs_n1", "matched_n1", "unmatched_n1", "held_obs_n2", "matched_n2",
                                           "unmatched_n2", "ref_mismatch", "match_rate_n1", "match_rate_n2")}))
    if cnt["ref_mismatch"] or meta["match_rate_n1"] < MIN_MATCH or meta["match_rate_n2"] < MIN_MATCH:
        raise SystemExit(f"match below {MIN_MATCH} or ref mismatches on {c}: outputs written but suspect (see meta_{c}.json)")


if __name__ == "__main__":
    main()
