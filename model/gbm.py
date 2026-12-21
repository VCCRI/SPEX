#!/usr/bin/env python3
"""Benchmark G: LightGBM on the binned features, predicting
singleton | observed directly. Shows how much calibration these features allow; not a candidate.

  gbm.py fit    --train-fold k --out dir [--spec specs/C4.json] [--feat work/feat] [--threads T] [--max-rounds N]
  gbm.py apply  --chrom N --model-dir dir --name G --held-val v [--feat ..] [--out work/eval] [--slice 20000000]
  gbm.py selftest

fit:   rows of work/feat/sample_chr*.parquet with n1 == 1, outcome > 0, fold == k; label outcome == 1. Features = union of
       specs/C4.json A and B names, with ctx5 in place of ctx7, all categorical. Whole 1-Mb blocks (block % 10 == 0) held out for
       early stopping. Writes model.txt and params.json (train = {"col": "fold", "val": k}) into dir.
       --spec (G5): features = union of that spec's A and B names (ctx7 -> ctx5); columns missing from the feature files are read
       from the side table <feat>_x (features_x.read_with_x, row alignment checked).
apply: same output files and schema as apply_eval.py (agg_chr{N}.parquet, ll_chr{N}.parquet under <out>/<name>/), built by
       calling apply_eval.aggregate. Only sets phat (N1 observed) and n2 (N2 observed synonymous) are written (no pvar, dnm).
       ll: n3 = 0 and ll3 = 0.0 (no three-outcome likelihood); nobs and llobs as in apply_eval. Only observed rows (outcome > 0)
       of the held fold are predicted. phat is clipped to [1e-7, 1 - 1e-7]. If the model uses side-table columns, they and the
       SPECS_X strata columns are attached from <feat>_x (features_x.AlignedSide), so the SPECS_X strata are written as in
       apply_eval.py; otherwise the side table is not read and the output is as before.
"""
import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np
import polars as pl
import pyarrow.parquet as pq

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import apply_eval  # noqa: E402
from apply_eval import SPECS  # noqa: E402

CLIP = 1e-7


def features(spec_path=os.path.join(D, "specs", "C4.json")):
    s = json.load(open(spec_path))
    names = []
    for f in list(s["A"]) + list(s["B"]):
        f = "ctx5" if f == "ctx7" else f
        if f not in names:
            names.append(f)
    return names


def to_matrix(df, feats):
    X = np.empty((df.height, len(feats)), dtype=np.float32)
    for i, f in enumerate(feats):
        X[:, i] = df[f].to_numpy()
    return X


def fit_rows(df, feats, out, k, threads, max_rounds, seed=1, params_extra=None, patience=50):
    import lightgbm as lgb
    df = df.filter((pl.col("n1") == 1) & (pl.col("outcome") > 0) & (pl.col("fold") == k))
    if df.height < 100:
        raise SystemExit(f"only {df.height} training rows")
    y = (df["outcome"].to_numpy() == 1).astype(np.float32)
    X = to_matrix(df, feats)
    val = (df["block"].to_numpy() % 10) == 0   # whole 1-Mb blocks held out for early stopping (neighbours correlate)
    del df
    cat = list(range(len(feats)))
    params = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05, "num_leaves": 255,
              "min_data_in_leaf": 1000, "min_data_per_group": 500, "cat_smooth": 100.0, "cat_l2": 50.0,
              "max_cat_threshold": 32, "max_cat_to_onehot": 4, "max_bin": 255, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "seed": seed, "num_threads": threads,
              "deterministic": True, "force_row_wise": True,
              "verbose": -1, **(params_extra or {})}
    dtr = lgb.Dataset(X[~val], y[~val], categorical_feature=cat, feature_name=feats, free_raw_data=True)
    dva = lgb.Dataset(X[val], y[val], categorical_feature=cat, feature_name=feats, reference=dtr, free_raw_data=True)
    ntr, nva = int((~val).sum()), int(val.sum())
    del X
    bst = lgb.train(params, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(patience, verbose=False)])
    os.makedirs(out, exist_ok=True)
    bst.save_model(os.path.join(out, "model.txt"), num_iteration=bst.best_iteration)
    info = {"train": {"col": "fold", "val": k}, "features": feats, "params": params, "best_iteration": bst.best_iteration,
            "n_train": ntr, "n_val": nva, "val_logloss": bst.best_score["valid_0"]["binary_logloss"],
            "base_rate": float(y.mean()), "max_rounds": max_rounds, "patience": patience}
    with open(os.path.join(out, "params.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return info


def fit(a):
    paths = sorted(glob.glob(os.path.join(a.feat, "sample_chr*.parquet")))
    if not paths:
        raise SystemExit(f"no sample files in {a.feat}")
    feats = features(a.spec)
    flt = (pl.col("n1") == 1) & (pl.col("outcome") > 0) & (pl.col("fold") == a.train_fold)
    cols = feats + ["n1", "outcome", "fold", "block"]
    xcols = sorted(set(feats) - set(pl.read_parquet_schema(paths[0])))
    if xcols:   # side table (features_x.py): same rows and order, alignment checked per file
        import features_x
        df = pl.concat([features_x.read_with_x(p, xcols).lazy().filter(flt).select(cols).collect() for p in paths])
    else:
        df = pl.scan_parquet(paths).filter(flt).select(cols).collect()
    info = fit_rows(df, feats, a.out, a.train_fold, a.threads, a.max_rounds, params_extra={"min_data_in_leaf": a.min_leaf,
                     "learning_rate": a.learning_rate, "num_leaves": a.num_leaves}, patience=a.patience)
    info["spec"] = os.path.abspath(a.spec)
    json.dump(info, open(os.path.join(a.out, "params.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "params"}))


def predict_df(df, bst, feats):
    return np.clip(bst.predict(to_matrix(df, feats), num_iteration=bst.best_iteration), CLIP, 1 - CLIP)


def score_slice(df, bst, feats):
    """Aggregates for one frame of the held fold: only phat and n2 sets, n3/ll3 zeroed."""
    df = df.filter((pl.col("outcome") > 0) & ((pl.col("n1") == 1) | (pl.col("n2") == 1)))
    if df.height == 0:
        return None
    ph = predict_df(df, bst, feats)
    z = np.zeros(df.height)
    pr = {"phat": ph, "pobs": np.full(df.height, 0.5), "m": np.ones(df.height), "lp0": z, "lp1": z, "lp2": z}
    agg, ll = apply_eval.aggregate(df, pr)
    agg = agg.filter(pl.col("set").is_in(["phat", "n2"]))
    ll = ll.with_columns(pl.col("n3") * 0, pl.col("ll3") * 0.0)
    return agg, ll


def combine(aggs, lls):
    keys = ["set", "spec", "key", "fold", "block"]
    agg = pl.concat(aggs).group_by(keys).agg(pl.col("n").sum(), pl.col("O").sum(), pl.col("E").sum(), pl.col("V").sum())
    ll = pl.concat(lls).group_by(["fold", "block"]).agg(pl.col("n3").sum(), pl.col("ll3").sum(), pl.col("nobs").sum(),
                                                        pl.col("llobs").sum())
    return agg, ll


def load_model(model_dir):
    import lightgbm as lgb
    info = json.load(open(os.path.join(model_dir, "params.json")))
    return lgb.Booster(model_file=os.path.join(model_dir, "model.txt")), info


def apply(a):
    info_path = os.path.join(a.model_dir, "params.json")
    tr = json.load(open(info_path)).get("train")
    if not tr or tr.get("col") != "fold" or tr.get("val") == a.held_val:
        raise SystemExit(f"model trained on {tr}; refusing to score fold == {a.held_val}")
    bst, info = load_model(a.model_dir)
    feats = info["features"]
    c = f"chr{a.chrom}"
    od = os.path.join(a.out, a.name)
    os.makedirs(od, exist_ok=True)
    want = set(feats) | {k for s in SPECS for k in s} | {"fold", "block", "outcome", "n1", "n2", "dnm"}
    fp = os.path.join(a.feat, f"{c}.parquet")
    pf = pq.ParquetFile(fp)
    xcols = sorted(want - set(pf.schema_arrow.names))
    side = None
    if xcols:   # side table: model columns plus the SPECS_X strata columns, as apply_eval.py
        import features_x
        xcols = sorted(set(xcols) | {k for s in apply_eval.SPECS_X for k in s})
        side = features_x.AlignedSide(features_x.side_path(fp), xcols, a.slice)
    need = sorted((want - set(xcols)) | ({"pos", "sub6"} if side is not None else set()))   # pos, sub6: row-alignment check
    aggs, lls = [], []
    for batch in pf.iter_batches(batch_size=a.slice, columns=need):
        df = pl.from_arrow(batch)
        if side is not None:
            df = features_x.attach(df, side.take(df.height), xcols)
        df = df.filter(pl.col("fold") == a.held_val)
        r = score_slice(df, bst, feats) if df.height else None
        if r:
            aggs.append(r[0])
            lls.append(r[1])
    if side is not None:
        side.finish()
    if not aggs:
        raise SystemExit(f"no observed rows with fold == {a.held_val} on {c}")
    agg, ll = combine(aggs, lls)
    agg.write_parquet(os.path.join(od, f"agg_{c}.parquet"))
    ll.write_parquet(os.path.join(od, f"ll_{c}.parquet"))
    print(c, a.name, "done", agg.height, "agg rows")


def synth(n, seed=0):
    """Synthetic chromosome frame with every column apply_eval.aggregate and the C4 features need."""
    rng = np.random.default_rng(seed)
    feats = features()
    levels = {"ctx3": 96, "ctx5": 1536, "methx": 52, "cgi6": 24, "rt6": 66, "rec6": 66, "gc6": 66, "h3k9_6": 12,
              "dnase6": 12, "telo6": 24, "nbr": 2, "tss6": 30, "te6": 48, "g4_6": 12, "zdna6": 12, "simple6": 12,
              "mcg6": 12, "covb": 6, "cov10b": 4, "bval": 11, "ws_rec": 33, "tech": 24}
    cols = {f: rng.integers(0, min(levels[f], 4) if f not in ("ctx3", "covb", "rt6") else levels[f], n).astype(np.int16) for f in feats}
    cols["ctx5"] = (cols["ctx3"].astype(np.int32) * 16 + rng.integers(0, 16, n)).astype(np.int16)  # nested, as in features.py
    for f in {k for s in SPECS for k in s}:
        cols.setdefault(f, rng.integers(0, 6, n).astype(np.int16))
    block = rng.integers(0, 100, n)
    cols["block"] = (1000 + block).astype(np.int32)
    cols["blk10"] = (block % 10).astype(np.int16)
    cols["fold"] = (block % 2).astype(np.int8)
    # known structure: logit p depends on ctx3 level, covb and rt6 (all categorical)
    eff3 = np.random.default_rng(5).normal(0, 0.5, 96)
    logit = -0.6 + eff3[cols["ctx3"]] - 0.15 * cols["covb"] + 0.4 * (cols["rt6"] % 6 == 2)
    p = 1 / (1 + np.exp(-logit))
    obs = rng.random(n) < 0.5
    single = rng.random(n) < p
    cols["outcome"] = np.where(obs, np.where(single, 1, 2), 0).astype(np.int8)
    cols["n1"] = np.ones(n, dtype=np.int8)
    cols["n2"] = (rng.random(n) < 0.1).astype(np.int8)
    cols["dnm"] = (rng.random(n) < 0.01).astype(np.int8)
    return pl.DataFrame(cols), p


def selftest(a):
    import shutil
    base = os.path.join(D, "work", "tmp_gbm")
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(os.path.join(base, "feat"))
    try:
        df, p = synth(1_600_000)
        df.write_parquet(os.path.join(base, "feat", "chr1.parquet"))
        df.write_parquet(os.path.join(base, "feat", "sample_chr1.parquet"))
        sel = argparse.Namespace(feat=os.path.join(base, "feat"), train_fold=0, spec=os.path.join(D, "specs", "C4.json"),
                                 out=os.path.join(base, "model"), threads=a.threads,
                                 max_rounds=300, min_leaf=100, learning_rate=0.05, num_leaves=255, patience=50)
        fit(sel)
        ap = argparse.Namespace(chrom=1, model_dir=sel.out, name="G", held_val=1, feat=sel.feat,
                                out=os.path.join(base, "eval"), slice=150_000)
        apply(ap)
        # refusal check
        try:
            apply(argparse.Namespace(**{**vars(ap), "held_val": 0}))
            raise AssertionError("did not refuse training fold")
        except SystemExit as e:
            assert "refusing" in str(e)
        agg = pl.read_parquet(os.path.join(ap.out, "G", "agg_chr1.parquet"))
        ll = pl.read_parquet(os.path.join(ap.out, "G", "ll_chr1.parquet"))
        # reference schema from apply_eval.aggregate on the same frame (fold 1 rows, observed, fake predictions)
        d1 = df.filter(pl.col("fold") == 1)
        z = np.zeros(d1.height)
        ra, rl = apply_eval.aggregate(d1, {"phat": np.full(d1.height, 0.5), "pobs": np.full(d1.height, 0.5),
                                           "m": np.ones(d1.height), "lp0": z, "lp1": z, "lp2": z})
        ra = ra.group_by(["set", "spec", "key", "fold", "block"]).agg(pl.col("n").sum(), pl.col("O").sum(), pl.col("E").sum(),
                                                                       pl.col("V").sum())
        rl = rl.group_by(["fold", "block"]).agg(pl.col("n3").sum(), pl.col("ll3").sum(), pl.col("nobs").sum(), pl.col("llobs").sum())
        assert agg.schema == ra.schema, (agg.schema, ra.schema)
        assert ll.schema == rl.schema, (ll.schema, rl.schema)
        assert set(agg["set"].unique()) == {"phat", "n2"}
        assert (ll["n3"] == 0).all() and (ll["ll3"] == 0.0).all()
        assert set(agg["spec"].unique()) == set("+".join(k) for k in SPECS)
        # same keys as reference for the sets present
        rk = ra.filter(pl.col("set").is_in(["phat", "n2"]))
        assert agg.height == rk.height, (agg.height, rk.height)
        # calibration: overall and by ctx3 and covb strata, against the true generating p on held rows
        ph = agg.filter((pl.col("set") == "phat") & (pl.col("spec") == "sub6"))
        O, E, V = ph["O"].sum(), ph["E"].sum(), ph["V"].sum()
        z_all = (O - E) / V ** 0.5
        print(f"overall O={O:.0f} E={E:.1f} z={z_all:.2f}")
        assert abs(z_all) < 4
        # boosting shrinks slightly, so the tolerance is on the mean difference (O - E) / n per stratum, not on z
        for sp, tol in (("ctx3", 0.05), ("covb", 0.02), ("rt6", 0.05)):
            g = agg.filter((pl.col("set") == "phat") & (pl.col("spec") == sp)).group_by("key").agg(
                pl.col("n").sum(), pl.col("O").sum(), pl.col("E").sum())
            d = ((g["O"] - g["E"]) / g["n"]).to_numpy()
            print(sp, "strata", len(d), "rms d", round(float(np.sqrt(np.mean(d ** 2))), 4), "max|d|", round(float(np.abs(d).max()), 4))
            assert np.abs(d).max() < tol, (sp, np.abs(d).max())
        assert abs(O - E) / ph["n"].sum() < 0.005
        # discrimination vs truth: mean abs error of phat to true p is not available per row here; check llobs beats base rate
        base_rate = json.load(open(os.path.join(sel.out, "params.json")))["base_rate"]
        o1 = d1.filter(pl.col("outcome") > 0)
        y = (o1["outcome"].to_numpy() == 1)
        ll_base = np.mean(np.where(y, np.log(base_rate), np.log(1 - base_rate)))
        ll_g = ll["llobs"].sum() / ll["nobs"].sum()
        print(f"llobs/site G {ll_g:.4f} vs base rate {ll_base:.4f}")
        assert ll_g > ll_base
        print("agg schema", dict(agg.schema))
        print("ll schema", dict(ll.schema))
        print("SELFTEST OK")
    finally:
        if not a.keep:
            shutil.rmtree(base, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--train-fold", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--spec", default=os.path.join(D, "specs", "C4.json"), help="feature spec (A and B names; default C4 = G, G2)")
    f.add_argument("--feat", default=os.path.join(D, "work", "feat"))
    f.add_argument("--threads", type=int, default=int(os.environ.get("PBS_NCPUS", os.cpu_count() or 1)))
    f.add_argument("--max-rounds", type=int, default=1000)
    f.add_argument("--min-leaf", type=int, default=1000, help="min_data_in_leaf")
    f.add_argument("--learning-rate", type=float, default=0.05)
    f.add_argument("--num-leaves", type=int, default=255)
    f.add_argument("--patience", type=int, default=50, help="early-stopping rounds without validation improvement")
    g = sp.add_parser("apply")
    g.add_argument("--chrom", type=int, required=True)
    g.add_argument("--model-dir", required=True)
    g.add_argument("--name", default="G")
    g.add_argument("--held-val", type=int, required=True)
    g.add_argument("--feat", default=os.path.join(D, "work", "feat"))
    g.add_argument("--out", default=os.path.join(D, "work", "eval"))
    g.add_argument("--slice", type=int, default=20_000_000)
    s = sp.add_parser("selftest")
    s.add_argument("--threads", type=int, default=1)
    s.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    {"fit": fit, "apply": apply, "selftest": selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
