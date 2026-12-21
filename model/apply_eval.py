#!/usr/bin/env python3
"""Apply a fitted model to one chromosome's feature table and write block-level aggregates for evaluation.

Reads the feature parquet in row slices; predicts once per slice in numpy with exactly the fitter's formulas and clamps
(fit_model.Model.probs); aggregates are additive, summed over slices at the end. Memory is bounded by the slice size.
Refuses to score rows of the fold the model was trained on (params.json 'train').

Per strata spec x fold x block, written to <out>/<model>/agg_chr{N}.parquet with a 'set' column:
  phat   N1 observed sites (outcome > 0): n, O = #singletons, E = sum phat, V = sum phat(1 - phat)
  pvar   N1 all sites: n, O = #observed, E = sum pobs, V = sum pobs(1 - pobs), pobs = 1 - P0
  n2     N2 observed synonymous sites (any region): as phat
  dnm    all sites: n, O = #de novo SNVs, E = sum m (relative rate; scaled to the de novo total in evaluate.py), V = 0
Per fold x block, <out>/<model>/ll_chr{N}.parquet: n3, ll3 (three-outcome log-likelihood, N1 all), nobs, llobs
(singleton | observed, N1 observed).
--ref n1s (N1 sensitivity check, 50 kb / 2 kb reference, a subset of N1) uses column n1s in place of n1 for the phat
and pvar sets and for ll; n2 and dnm are unchanged. Write those runs to a separate --out root (e.g. work/eval_n1s).
"""
import argparse
import json
import os

import numpy as np
import polars as pl
import pyarrow.parquet as pq

D = os.path.dirname(os.path.abspath(__file__))
SPECS = [["sub6"], ["ctx3"], ["ctx3", "methx"], ["methx"], ["cgi6"], ["rt6"], ["rec6"], ["gc6"], ["bval"], ["h3k9_6"],
         ["dnase6"], ["telo6"], ["tss6"], ["te6"], ["mcg6"], ["g4_6"], ["zdna6"], ["simple6"], ["covb"], ["cov10b"], ["tech"], ["nbr"],
         ["ws_rec"], ["blk10"], ["tcls"]]
# strata on the side-table columns (features_x.py); used only when those columns are in the frame, so models scored without the
# side table (C0-C4, score_imaps.py, gbm.py) write exactly the SPECS above
SPECS_X = [["anc"], ["lcr"], ["gtest"], ["gtest6"], ["reg10"], ["exd6"]]   # reg10, exd6: only in work/featr_x
# Joint island x methylation strata (cgi6 already holds island x CpG x sub6). Added only for side-table
# runs (anc present: side-table models, --xstrata). Outputs written before this change lack it; compare n_fail and median rms d
# only over specs shared by the models compared.
SPECS_XJ = [["cgi6", "methx"]]


def specs_for(df):
    out = SPECS + [s for s in SPECS_X if all(k in df.columns for k in s)]
    if "anc" in df.columns:
        out += [s for s in SPECS_XJ if all(k in df.columns for k in s)]
    return out


def predict(df, par):
    """numpy mirror of fit_model.Model.probs (same clamps). Returns dict of arrays."""
    ea = np.full(df.height, par["a0"])
    for f, w in par["A"].items():
        ea += np.asarray(w)[df[f].to_numpy().astype(np.int64)]
    eb = np.full(df.height, par["b0"])
    for f, w in par["B"].items():
        eb += np.asarray(w)[df[f].to_numpy().astype(np.int64)]
    ea, eb = np.clip(ea, -30, 15), np.clip(eb, -20, 20)
    th_all = np.exp(np.clip(np.log(np.asarray(par["theta"])), -12, 6))
    tc = par["spec"].get("theta_class")
    th = th_all[df[tc].to_numpy().astype(np.int64)] if tc else np.full(df.height, th_all[0])
    m = np.exp(ea)
    l1p = np.log1p(m * th)
    lp0 = -l1p / th
    logpi = -np.logaddexp(0, -eb)
    lp1 = logpi + ea - (1 / th + 1) * l1p
    pobs = -np.expm1(lp0)
    P1 = np.exp(lp1)
    P2 = np.maximum(pobs - P1, 1e-300)
    phat = P1 / pobs
    if not (np.isfinite(phat).all() and np.isfinite(lp0).all()):
        raise SystemExit("non-finite predictions")
    return {"m": m, "lp0": lp0, "lp1": lp1, "lp2": np.log(P2), "pobs": pobs, "phat": phat}


def aggregate(df, pr, ref="n1"):
    y = df["outcome"].to_numpy()
    obs = y > 0
    single = (y == 1).astype(float)
    n1 = df[ref].to_numpy() == 1
    n2 = (df["n2"].to_numpy() == 1) & obs
    specs = specs_for(df)
    base = df.select(["fold", "block"] + sorted({k for s in specs for k in s})).with_columns(
        pl.Series("phat", pr["phat"]), pl.Series("pobs", pr["pobs"]), pl.Series("m", pr["m"]),
        pl.Series("single", single), pl.Series("obsf", obs.astype(float)), pl.Series("dnmf", df["dnm"].to_numpy().astype(float)))
    sets = {"phat": (base.filter(pl.Series(n1 & obs)), "single", "phat"),
            "pvar": (base.filter(pl.Series(n1)), "obsf", "pobs"),
            "n2": (base.filter(pl.Series(n2)), "single", "phat"),
            "dnm": (base, "dnmf", "m")}
    parts = []
    for keys in specs:
        name = "+".join(keys)
        for st, (b, o, e) in sets.items():
            v = (pl.col(e) * (1 - pl.col(e))).sum() if st != "dnm" else pl.lit(0.0)
            g = b.group_by(keys + ["fold", "block"]).agg(pl.len().alias("n"), pl.col(o).sum().alias("O"),
                                                         pl.col(e).sum().alias("E"), v.alias("V"))
            g = g.with_columns(pl.concat_str([pl.col(k).cast(pl.String) for k in keys], separator="|").alias("key"),
                               pl.lit(name).alias("spec"), pl.lit(st).alias("set")).drop(keys)
            parts.append(g)
    ll3 = np.where(y == 0, pr["lp0"], np.where(y == 1, pr["lp1"], pr["lp2"]))
    llo = np.where(y == 1, np.log(np.maximum(pr["phat"], 1e-300)), np.log(np.maximum(1 - pr["phat"], 1e-300)))
    ll = pl.DataFrame({"fold": df["fold"], "block": df["block"], "n1": n1, "obs": obs, "ll3": ll3, "llo": llo})
    ll = ll.filter(pl.col("n1")).group_by(["fold", "block"]).agg(
        pl.len().alias("n3"), pl.col("ll3").sum(), pl.col("obs").cast(pl.Int64).sum().alias("nobs"),
        pl.when(pl.col("obs")).then(pl.col("llo")).otherwise(0.0).sum().alias("llobs"))
    return pl.concat(parts, how="vertical_relaxed"), ll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", type=int, required=True)
    ap.add_argument("--params", required=True, help="params.json of a model fitted on other rows")
    ap.add_argument("--model", required=True)
    ap.add_argument("--feat", default=os.path.join(D, "work", "feat"))
    ap.add_argument("--out", default=os.path.join(D, "work", "eval"))
    ap.add_argument("--held-col", default="fold")
    ap.add_argument("--held-val", type=int, required=True, help="score only rows with held-col == value")
    ap.add_argument("--slice", type=int, default=20_000_000)
    ap.add_argument("--ref", choices=["n1", "n1s"], default="n1", help="neutral reference column for phat, pvar and ll")
    ap.add_argument("--xstrata", action="store_true", help="also report the SPECS_X strata (side table <feat>_x) for a model that "
                    "does not use side-table columns (on automatically when it does)")
    a = ap.parse_args()
    c = f"chr{a.chrom}"
    par = json.load(open(a.params))
    tr = par.get("train")
    if not tr or tr.get("col") != a.held_col or tr.get("val") == a.held_val:
        raise SystemExit(f"params trained on {tr}; refusing to score {a.held_col} == {a.held_val}")
    if tr.get("ref", "n1") != a.ref:
        print(f"note: params fitted on ref {tr.get('ref', 'n1 (no filter)')}, scoring with --ref {a.ref}", flush=True)
    od = os.path.join(a.out, a.model)
    os.makedirs(od, exist_ok=True)
    fp = os.path.join(a.feat, f"{c}.parquet")
    pf = pq.ParquetFile(fp)
    sp = par["spec"]
    need = set(sp["A"]) | set(sp["B"]) | ({sp["theta_class"]} if sp.get("theta_class") else set())
    xcols = sorted(need - set(pf.schema_arrow.names))
    if xcols or a.xstrata:   # side table (features_x.py): model columns plus the SPECS_X strata columns
        import features_x
        sp_x = features_x.side_path(fp)
        have = set(pq.ParquetFile(sp_x).schema_arrow.names)
        xcols = sorted(set(xcols) | ({k for s in SPECS_X for k in s} & have))
        side = features_x.AlignedSide(sp_x, xcols, a.slice)
    else:
        side = None
    aggs, lls = [], []
    for batch in pf.iter_batches(batch_size=a.slice):
        df = pl.from_arrow(batch)
        if side is not None:
            df = features_x.attach(df, side.take(df.height), xcols)
        df = df.filter(pl.col(a.held_col) == a.held_val)
        if df.height == 0:
            continue
        g, ll = aggregate(df, predict(df, par), a.ref)
        aggs.append(g)
        lls.append(ll)
    if side is not None:
        side.finish()
    if not aggs:
        raise SystemExit(f"no rows with {a.held_col} == {a.held_val} on {c}")
    keys = ["set", "spec", "key", "fold", "block"]
    agg = pl.concat(aggs).group_by(keys).agg(pl.col("n").sum(), pl.col("O").sum(), pl.col("E").sum(), pl.col("V").sum())
    agg.write_parquet(os.path.join(od, f"agg_{c}.parquet"))
    pl.concat(lls).group_by(["fold", "block"]).agg(pl.col("n3").sum(), pl.col("ll3").sum(), pl.col("nobs").sum(),
                                                   pl.col("llobs").sum()).write_parquet(os.path.join(od, f"ll_{c}.parquet"))
    print(c, a.model, "done", agg.height, "agg rows")


if __name__ == "__main__":
    main()
