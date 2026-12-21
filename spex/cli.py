"""spex command line.
  spex score (--vcf FILE | --bed FILE | --tsv FILE) [options] [-o caps.tsv]
  spex download --data DIR"""
import argparse
import hashlib
import os
import sys
import urllib.request

import pandas as pd

from . import __version__, core, inputs

# Zenodo record of the data files (set when deposited). Files: spex_gnomad41_chr1..22.parquet and MANIFEST.tsv (md5 per file).
DATA_URL = os.environ.get("SPEX_DATA_URL", "")
WARN_DROP = 0.5     # warn when more than this share of queried SNVs is not in gnomAD


def _score(a):
    data = a.data or os.environ.get("SPEX_DATA")
    core.check_data(data)
    if a.vcf:
        v, n, groups = inputs.read_vcf(a.vcf, a.group_info)
    elif a.tsv:
        v, n, groups = inputs.read_tsv(a.tsv, a.group_col)
    else:
        v, n, groups = inputs.read_bed(a.bed, a.bed_groups)
    if a.bed:
        d, m = core.lookup_regions(v, data, a.threads)
    else:
        d, m = core.lookup_variants(v, data, a.threads)
    n.update(m)
    T, nfail = core.caps_table(d, groups, filters=not a.no_filters, nboot=a.bootstrap, seed=a.seed)
    n["fail fit filters"] = nfail; n["fit filters applied"] = not a.no_filters
    for k, val in n.items():
        print(f"spex: {k}: {val:,}" if isinstance(val, int) and not isinstance(val, bool) else f"spex: {k}: {val}", file=sys.stderr)
    if not a.bed and m["queried SNVs"]:
        drop = m["not observed in gnomAD v4.1 genomes"] / m["queried SNVs"]
        if drop > WARN_DROP:
            print(f"spex: WARNING: {drop:.0%} of the queried SNVs are not in gnomAD v4.1 genomes. CAPS describes only the observed ones, "
                  "which for a sample's own calls are biased towards common variants (see README).", file=sys.stderr)
    if a.per_variant:
        d.rename(columns={"grp": "group"}).to_csv(a.per_variant, sep="\t", index=False, float_format="%.6g")
    T.to_csv(a.out or sys.stdout, sep="\t", index=False, float_format="%.5f")


def _md5(f):
    h = hashlib.md5()
    with open(f, "rb") as x:
        for b in iter(lambda: x.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _download(a):
    url = a.url or DATA_URL
    if not url:
        raise SystemExit("spex: the data files are not yet deposited; give --url or set SPEX_DATA_URL")
    os.makedirs(a.data, exist_ok=True); url = url.rstrip("/")
    man = os.path.join(a.data, "MANIFEST.tsv"); urllib.request.urlretrieve(f"{url}/MANIFEST.tsv", man)
    M = pd.read_csv(man, sep="\t", dtype=str)
    want = {f"{core.DATA_PREFIX}{c}.parquet" for c in range(1, 23)}
    if set(M.file) != want:
        raise SystemExit(f"spex: {url}/MANIFEST.tsv does not list exactly the 22 autosome files")
    for f, h in zip(M.file, M.md5):
        p = os.path.join(a.data, f)
        if os.path.exists(p) and _md5(p) == h:
            print(f"spex: {f} present", file=sys.stderr); continue
        print(f"spex: downloading {f}", file=sys.stderr); urllib.request.urlretrieve(f"{url}/{f}", p + ".part")
        if _md5(p + ".part") != h:
            raise SystemExit(f"spex: {f}: md5 mismatch after download; run again")
        os.replace(p + ".part", p)
    print(f"spex: data ready in {a.data}; use --data {a.data} or export SPEX_DATA={a.data}", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spex", description="CAPS (context-adjusted proportion of singletons) of variant sets, "
                                 "gnomAD v4.1 genomes, GRCh38 autosomal SNVs.")
    ap.add_argument("--version", action="version", version=f"spex {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="CAPS of a variant set (VCF, BED or TSV)")
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("--vcf", help="VCF or VCF.gz of query variants (multiallelic records are split; non-SNVs dropped)")
    src.add_argument("--bed", help="BED of regions: every gnomAD SNV inside them is scored")
    src.add_argument("--tsv", help="TSV with header chrom, pos, ref, alt (1-based, + strand)")
    s.add_argument("--group-info", help="VCF: INFO key whose value is the group (CAPS per group)")
    s.add_argument("--bed-groups", action="store_true", help="BED: 4th column is the group (CAPS per group)")
    s.add_argument("--group-col", help="TSV: column with the group (CAPS per group)")
    s.add_argument("--data", help="directory of the data files (default: $SPEX_DATA)")
    s.add_argument("--no-filters", action="store_true", help="include SNVs failing the fit filters (not recommended)")
    s.add_argument("--per-variant", help="also write the matched SNVs with phat, singleton and filter flags to this TSV")
    s.add_argument("--bootstrap", type=int, default=500, help="block bootstrap replicates (default 500, at least 1)")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("-o", "--out", help="output TSV (default stdout)")
    s.set_defaults(func=_score)
    dl = sub.add_parser("download", help="download and check the data files")
    dl.add_argument("--data", required=True, help="directory to put the data files in (about 3.5 GB)")
    dl.add_argument("--url", help="base URL of the data files (default: the Zenodo record)")
    dl.set_defaults(func=_download)
    a = ap.parse_args(argv)
    if a.cmd == "score":
        if a.bootstrap < 1:
            ap.error("--bootstrap must be at least 1")
        bad = [o for o, ok in (("--group-info", a.vcf), ("--bed-groups", a.bed), ("--group-col", a.tsv))
               if getattr(a, o[2:].replace("-", "_")) and not ok]
        if bad:
            ap.error(f"{', '.join(bad)} does not match the input type")
    a.func(a)


if __name__ == "__main__":
    main()
