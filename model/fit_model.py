#!/usr/bin/env python3
"""Fitter for the three-outcome latent-mutation model.

Per possible SNV i with outcome y in {0 not observed, 1 singleton, 2 AC >= 2}:
  layer A  log m_i   = a0 + sum_f wA_f[x_if]     (m = mean expected latent mutations, rate x genealogy length)
  layer B  logit pi_i = b0 + sum_f wB_f[x_if]     (chance one mutation appears as AC = 1)
  lambda_i ~ Gamma(mean m_i, shape 1/theta_g), g = rate class of i (theta fitted per class)
  P0 = (1 + m theta)^(-1/theta); P1 = pi m (1 + m theta)^(-1/theta - 1); P2 = 1 - P0 - P1
  phat = P1 / (1 - P0)  (singleton | observed)
All features are categorical integer codes (interactions are pre-combined into one code by the caller). Ridge penalty
lambda_f * ||w_f||^2 per feature. Full-batch L-BFGS in float64 (torch, CPU).

Feature spec (JSON): {"A": {"feat": [n_levels, ridge], ...}, "B": {...}, "theta_class": "col", "n_theta": 3}

Subcommands
  fit       --data <parquet glob> --spec spec.json --out dir [--fold-train k] [--max-iter N] [--ref n1|n1s|inb]
            (spec columns missing from the data files are read from the side tables <dir>_x/<file> of features_x.py)
            (--ref c: fit only rows with c == 1; default no row filter. n1s = N1 sensitivity reference; recorded in
             params.json train.ref)
            [--dn-data <parquet glob> --dn-weight w]  joint de novo term (build_dnsample.py rows): de novo SNVs are a
            multinomial draw over all sites with probability m_i / sum_j m_j, so the term adds
            w * (D log sum_u m_u - sum_i c_i log m_i), c_i = dnm count, D = sum c_i, u = the uniform-sample rows (u == 1);
            the sum over all sites is estimated by the uniform sample up to a constant, which drops out of the gradient.
            Rows are filtered by --fold-train as the main data (not by --ref). --dn-col picks the count column.
  selftest  simulate data with known parameters; check recovery and calibration
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


class Model(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.a0 = torch.nn.Parameter(torch.tensor(-3.0))
        self.b0 = torch.nn.Parameter(torch.tensor(0.5))
        self.wA = torch.nn.ParameterDict({f: torch.nn.Parameter(torch.zeros(n)) for f, (n, _) in spec["A"].items()})
        self.wB = torch.nn.ParameterDict({f: torch.nn.Parameter(torch.zeros(n)) for f, (n, _) in spec["B"].items()})
        self.log_theta = torch.nn.Parameter(torch.full((spec.get("n_theta", 1),), -2.0))

    def eta(self, X):
        ea = self.a0 + sum(self.wA[f][X[f]] for f in self.wA)
        eb = self.b0 + sum(self.wB[f][X[f]] for f in self.wB)
        return ea, eb

    def probs(self, X):
        """returns log P0, log P1, log P2, phat"""
        ea, eb = self.eta(X)
        ea, eb = ea.clamp(-30.0, 15.0), eb.clamp(-20.0, 20.0)
        lt = self.log_theta.clamp(-12.0, 6.0)
        m = torch.exp(ea)
        th = torch.exp(lt)[X[self.spec["theta_class"]]] if self.spec.get("theta_class") else torch.exp(lt)[0]
        l1p = torch.log1p(m * th)
        logP0 = -l1p / th
        logpi = torch.nn.functional.logsigmoid(eb)
        logP1 = logpi + ea - (1.0 / th + 1.0) * l1p
        one_m_P0 = -torch.expm1(logP0)
        P2 = (one_m_P0 - torch.exp(logP1)).clamp_min(1e-300)
        return logP0, logP1, torch.log(P2), torch.exp(logP1) / one_m_P0

    def penalty(self):
        pen = 0.0
        for layer, w in (("A", self.wA), ("B", self.wB)):
            for f, (_, lam) in self.spec[layer].items():
                pen = pen + lam * (w[f] ** 2).sum()
        return pen


def nll(model, X, y, w=None):
    lp0, lp1, lp2, _ = model.probs(X)
    ll = torch.where(y == 0, lp0, torch.where(y == 1, lp1, lp2))
    if w is not None:
        ll = ll * w
    return -ll.sum()


def dn_nll(model, Xd, cnt, u):
    """joint de novo term without its weight (see module docstring)."""
    ea, _ = model.eta(Xd)
    ea = ea.clamp(-30.0, 15.0)
    return cnt.sum() * torch.logsumexp(ea[u], 0) - (cnt * ea).sum()


def fit(model, X, y, max_iter=300, tol=1e-9, gtol=1e-8, log_every=10, extra=None, w=None):
    """Stops when the per-site loss after an outer step changes by < tol AND max |grad| / n < gtol, or at max_iter.
    Exits on a non-finite loss."""
    opt = torch.optim.LBFGS([p for p in model.parameters() if p.requires_grad], lr=1.0, max_iter=20, history_size=50, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-10, tolerance_change=1e-14)
    n = len(y) if w is None else float(w.sum())
    prev = None
    hist = []
    t0 = time.time()
    for it in range(max_iter):
        def closure():
            opt.zero_grad()
            loss = nll(model, X, y, w) + model.penalty() + (extra(model) if extra else 0.0)
            loss.backward()
            return loss
        opt.step(closure)
        opt.zero_grad()
        lt = nll(model, X, y, w) + model.penalty() + (extra(model) if extra else 0.0)   # loss after the step
        lt.backward()
        loss = lt.item()
        if not math.isfinite(loss):
            sys.exit(f"non-finite loss at iter {it}")
        gmax = max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None) / n
        hist.append(loss / n)
        if it % log_every == 0:
            print(f"iter {it} loss/site {loss / n:.8f} max|grad|/n {gmax:.2e} {time.time() - t0:.0f}s", flush=True)
        if prev is not None and abs(prev - loss) / n < tol and gmax < gtol:
            break
        prev = loss
    model.final_gmax = gmax
    return hist


def export(model, out, train=None):
    os.makedirs(out, exist_ok=True)
    par = {"train": train, "a0": model.a0.item(), "b0": model.b0.item(), "theta": torch.exp(model.log_theta).tolist(),
           "A": {f: w.detach().numpy().tolist() for f, w in model.wA.items()},
           "B": {f: w.detach().numpy().tolist() for f, w in model.wB.items()}, "spec": model.spec}
    with open(os.path.join(out, "params.json"), "w") as fh:
        json.dump(par, fh)
    return par


def load(path):
    par = json.load(open(path))
    m = Model(par["spec"])
    with torch.no_grad():
        m.a0.fill_(par["a0"])
        m.b0.fill_(par["b0"])
        m.log_theta.copy_(torch.log(torch.tensor(par["theta"])))
        for layer, w in (("A", m.wA), ("B", m.wB)):
            for f, v in par[layer].items():
                assert len(v) == par["spec"][layer][f][0], (layer, f)
                w[f].copy_(torch.tensor(v))
    return m


def to_tensors(df, spec):
    cols = set(spec["A"]) | set(spec["B"]) | ({spec["theta_class"]} if spec.get("theta_class") else set())
    nulls = {c: df[c].null_count() for c in list(cols) + ["outcome"] if df[c].null_count()}
    if nulls:
        sys.exit(f"nulls in columns: {nulls}")
    X = {c: torch.from_numpy(df[c].to_numpy().astype(np.int64)) for c in cols}
    for layer in ("A", "B"):
        for f, (n, _) in spec[layer].items():
            mx = int(X[f].max())
            if mx >= n or int(X[f].min()) < 0:
                sys.exit(f"feature {f} has codes outside 0..{n - 1} (max {mx})")
    if spec.get("theta_class"):
        tc = X[spec["theta_class"]]
        if int(tc.min()) < 0 or int(tc.max()) >= spec.get("n_theta", 1):
            sys.exit("theta_class codes outside 0..n_theta-1")
    y = torch.from_numpy(df["outcome"].to_numpy().astype(np.int64))
    if int(y.min()) < 0 or int(y.max()) > 2:
        sys.exit("outcome must be 0, 1 or 2")
    return X, y


def cmd_fit(a):
    import polars as pl
    spec = json.load(open(a.spec))
    paths = sorted(glob.glob(a.data))
    if not paths:
        sys.exit(f"no files match {a.data}")
    need = set(spec["A"]) | set(spec["B"]) | ({spec["theta_class"]} if spec.get("theta_class") else set())
    xcols = sorted(need - set(pl.read_parquet_schema(paths[0])))
    def rows(lf):
        if a.fold_train is not None:
            lf = lf.filter(pl.col(a.train_col) == a.fold_train)
        if a.ref is not None:
            lf = lf.filter(pl.col(a.ref) == 1)
        return lf
    if xcols:   # columns from the side table <dir>_x/<file> (features_x.py), same rows and order; filtered per file
        import features_x
        df = pl.concat([rows(features_x.read_with_x(p, xcols).lazy()).collect() for p in paths])
    else:
        df = rows(pl.scan_parquet(paths)).collect()
    print(f"rows {df.height:,}", flush=True)
    torch.set_num_threads(int(os.environ.get("PBS_NCPUS", os.cpu_count() or 1)))
    X, y = to_tensors(df, spec)
    w = None
    if a.weight_col:   # stratified sample, row weight = sampling fraction ratio
        if df[a.weight_col].null_count() or float(df[a.weight_col].min()) <= 0:
            sys.exit(f"{a.weight_col} must be positive and non-null")
        w = torch.from_numpy(df[a.weight_col].to_numpy().astype(np.float64))
        print(f"weighted rows: sum of weights {float(w.sum()):,.1f}", flush=True)
    model = Model(spec)
    if a.fix_theta:   # hold theta at another fit's values (pins the m-theta trade-off at CpG)
        th = json.load(open(a.fix_theta))["theta"]
        if len(th) != spec.get("n_theta", 1):
            sys.exit(f"--fix-theta has {len(th)} values, spec needs {spec.get('n_theta', 1)}")
        with torch.no_grad():
            model.log_theta.copy_(torch.log(torch.tensor(th)))
        model.log_theta.requires_grad_(False)
    extra = None
    if a.dn_data:
        dpaths = sorted(glob.glob(a.dn_data))
        if not dpaths or a.fold_train is None:
            sys.exit(f"--dn-data needs --fold-train and files matching {a.dn_data}")
        fr = {json.load(open(os.path.join(os.path.dirname(p) + "_x", os.path.basename(p)[:-8] + ".json")))["frac"] for p in dpaths}
        if len(fr) != 1:
            sys.exit(f"dnsample files built with different --frac: {fr}")
        import features_x
        dxc = sorted(need - set(pl.read_parquet_schema(dpaths[0])))
        dfd = pl.concat([(features_x.read_with_x(p, dxc) if dxc else pl.read_parquet(p)).lazy().filter(
            pl.col(a.train_col) == a.fold_train).collect() for p in dpaths])
        Xd, _ = to_tensors(dfd, spec)
        cnt = torch.from_numpy(dfd[a.dn_col].to_numpy().astype(np.float64))
        u = torch.from_numpy(dfd["u"].to_numpy() == 1)
        if int(u.sum()) == 0 or float(cnt.sum()) == 0:
            sys.exit("de novo sample has no uniform rows or no de novo SNVs in the training fold")
        print(f"de novo rows {dfd.height:,}: {int(cnt.sum()):,} de novo SNVs, {int(u.sum()):,} uniform rows", flush=True)
        extra = lambda mdl: a.dn_weight * dn_nll(mdl, Xd, cnt, u)
    hist = fit(model, X, y, a.max_iter, tol=a.tol, gtol=a.gtol, extra=extra, w=w)
    if a.fold_train is None:
        raise SystemExit("--fold-train is required (held-out evaluation needs a recorded training fold)")
    train = {"col": a.train_col, "val": a.fold_train}
    if a.ref is not None:
        train["ref"] = a.ref
    if a.fix_theta:
        train["fix_theta"] = a.fix_theta
    if a.weight_col:
        train["weight_col"] = a.weight_col
    if a.dn_data:
        train["dn_data"], train["dn_weight"], train["dn_col"] = a.dn_data, a.dn_weight, a.dn_col
    par = export(model, a.out, train)
    with torch.no_grad():
        ll = -nll(model, X, y, w).item()
    json.dump({"rows": df.height, "ll_per_site": ll / (df.height if w is None else float(w.sum())), "iters": len(hist), "loss_hist": hist,
               "final_max_grad_per_site": model.final_gmax, "tol": a.tol, "gtol": a.gtol,
               "theta": par["theta"], "a0": par["a0"], "b0": par["b0"],
               "dn_term": float(dn_nll(model, Xd, cnt, u).detach()) if a.dn_data else None}, open(os.path.join(a.out, "fit.json"), "w"), indent=1)
    print("done", ll / (df.height if w is None else float(w.sum())))


def cmd_selftest(a):
    rng = np.random.default_rng(7)
    n = 3_000_000
    ctx = rng.integers(0, 50, n)          # rate feature, wide range incl. hypermutable levels
    reg = rng.integers(0, 10, n)          # regional rate feature
    bg = rng.integers(0, 5, n)            # pi feature (genealogy / detection)
    tcls = (ctx >= 45).astype(int)        # theta class: "CpG-like" top levels
    a0, b0 = -3.0, 0.4
    wctx = np.linspace(-1.5, 1.5, 50); wctx[45:] += 2.5   # hypermutable classes: lambda near/above 1
    wctx -= wctx.mean()
    wreg = rng.normal(0, 0.3, 10); wreg -= wreg.mean()
    wbg = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])
    theta = np.array([0.3, 0.1])
    m = np.exp(a0 + wctx[ctx] + wreg[reg])
    pi = 1 / (1 + np.exp(-(b0 + wbg[bg])))
    th = theta[tcls]
    lam = rng.gamma(1 / th, m * th)
    k = rng.poisson(lam)
    # each latent mutation is a singleton with prob pi; the site is AC=1 only if exactly one mutation and it is a singleton
    single = (k == 1) & (rng.random(n) < pi)
    y = np.where(k == 0, 0, np.where(single, 1, 2))
    spec = {"A": {"ctx": [50, 0.01], "reg": [10, 0.01]}, "B": {"bg": [5, 0.01]}, "theta_class": "tcls", "n_theta": 2}
    X = {"ctx": torch.from_numpy(ctx), "reg": torch.from_numpy(reg), "bg": torch.from_numpy(bg), "tcls": torch.from_numpy(tcls)}
    yt = torch.from_numpy(y)
    model = Model(spec)
    fit(model, X, yt, max_iter=200, log_every=50)
    with torch.no_grad():
        est_ctx = (model.wA["ctx"] - model.wA["ctx"].mean()).numpy()
        est_reg = (model.wA["reg"] - model.wA["reg"].mean()).numpy()
        est_bg = (model.wB["bg"] - model.wB["bg"].mean()).numpy()
        est_th = torch.exp(model.log_theta).numpy()
        _, _, _, phat = model.probs(X)
    obs = y > 0
    e_ctx = np.max(np.abs(est_ctx - wctx))
    e_reg = np.max(np.abs(est_reg - wreg))
    e_bg = np.max(np.abs(est_bg - (wbg - wbg.mean())))
    print(f"max abs error: ctx {e_ctx:.3f}, reg {e_reg:.3f}, bg {e_bg:.3f}; theta est {est_th} true {theta}")
    # phat calibration among observed, by ctx level
    ph = phat.numpy()
    cal = []
    for lv in range(50):
        s = obs & (ctx == lv)
        if s.sum() > 2000:
            cal.append((y[s] == 1).mean() - ph[s].mean())
    rms = float(np.sqrt(np.mean(np.square(cal))))
    print(f"phat calibration by ctx: rms {rms:.4f} over {len(cal)} levels; hypermutable levels phat "
          f"{ph[obs & (ctx >= 45)].mean():.3f} vs observed {(y[obs & (ctx >= 45)] == 1).mean():.3f}")
    ok = e_ctx < 0.15 and e_reg < 0.05 and e_bg < 0.06 and rms < 0.01 and abs(est_th[0] - theta[0]) < 0.15
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--spec", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--fold-train", type=int, default=None, help="fit only rows with fold == k (predict the other fold later)")
    f.add_argument("--max-iter", type=int, default=300)
    f.add_argument("--tol", type=float, default=1e-9, help="stop when |change in loss|/n per outer step < tol ...")
    f.add_argument("--gtol", type=float, default=1e-8, help="... and max |grad|/n < gtol")
    f.add_argument("--train-col", default="fold", help="column used by --fold-train (wb for the within-block extra)")
    f.add_argument("--ref", choices=["n1", "n1s", "inb"], default=None, help="fit only rows with this column == 1 (default: no filter)")
    f.add_argument("--fix-theta", default=None, help="params.json whose theta is held fixed during the fit")
    f.add_argument("--dn-data", default=None, help="q30 joint de novo sample (build_dnsample.py) glob")
    f.add_argument("--dn-weight", type=float, default=1.0, help="weight of the de novo term")
    f.add_argument("--weight-col", default=None, help="per-row likelihood weight column")
    f.add_argument("--dn-col", default="dnm", help="de novo count column (dnm_ctrl: control cohorts only, dnm_ctrl_col.py)")
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"fit": cmd_fit, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
