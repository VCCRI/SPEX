#!/usr/bin/env python3
"""Held-out version of imaps_exact's final model (phat_v2 'k7dhax+acc'), fitted on one chromosome parity, written under --out.

imaps_exact's released per-SNV phat (run/phat_v2/rec/apply_avg) was fitted on all 22 autosomes, so on our held-out fold it is
in-sample (~210k cells of >= 500 neutral SNVs). This wrapper runs imaps_exact's own ie_final2.py unchanged (read-only import from
imaps_exact; all outputs go to --out) with the training chromosomes restricted to one parity, then applies it to the other
parity. Same switches as imaps_exact's fit (pbs_v2/fit_rec.pbs): model=t3x4d exon=avg backoff=excl ctx=k7 dnase=cg acc=on layer=v8.

  imaps_foldfit.py fit   --train odd|even --out work/imaps_fold/train_odd
  imaps_foldfit.py apply --fit work/imaps_fold/train_odd --out work/imaps_fold/train_odd/apply --chroms 2 4 6 ...

Fold convention: ours is fold = chrom % 2, so held-val 0 (even chromosomes) is scored from train_odd, held-val 1 from train_even.
apply writes phat_v2_chr{N}.parquet (same schema as imaps_exact's) and agg_chr{N}.parquet; config.json 'chroms' lists the training
chromosomes, which score_imaps.py reads to decide whether a chromosome is held out.
Run with imaps_exact's interpreter (needs duckdb + pandas), after `module load python3/3.12.1`:
  /g/data/jb96/steve/CAPS_extensions_2026/benchmark/venv/bin/python imaps_foldfit.py ...
Not for the login node: the fit needs a compute node (about 14 cpus, 190 GB per parity).
"""
import argparse
import os
import runpy
import sys

IE = "/g/data/jb96/steve/CAPS_extensions_2026/imaps_exact"
EXT = os.path.join(IE, "run", "full", "ext")
SWITCHES = ["model=t3x4d", "exon=avg", "backoff=excl", "ctx=k7", "dnase=cg", "acc=on", "layer=v8"]   # = run/phat_v2/rec/fit/config.json


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--train", choices=["odd", "even"], required=True)
    f.add_argument("--out", required=True)
    g = sp.add_parser("apply")
    g.add_argument("--fit", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--chroms", nargs="+", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if (os.path.realpath(out) + os.sep).startswith(os.path.realpath(IE) + os.sep):
        raise SystemExit("refusing to write under imaps_exact")
    sys.dont_write_bytecode = True   # no __pycache__ writes into imaps_exact
    sys.path.insert(0, IE)
    import ie_common
    if a.cmd == "fit":
        par = 1 if a.train == "odd" else 0
        ie_common.AUTOS = [c for c in ie_common.AUTOS if int(c) % 2 == par]   # ie_final2 fit trains on list(AUTOS)
        print("training chromosomes", ie_common.AUTOS, flush=True)
        sys.argv = ["ie_final2.py", "fit", EXT, out] + SWITCHES
    else:
        fit = os.path.abspath(a.fit)
        sys.argv = ["ie_final2.py", "apply", EXT, fit, out] + [str(c) for c in a.chroms]
    runpy.run_path(os.path.join(IE, "ie_final2.py"), run_name="__main__")


if __name__ == "__main__":
    main()
