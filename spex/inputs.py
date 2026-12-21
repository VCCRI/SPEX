"""Readers for the query variant sets: VCF, BED and TSV. Each returns a DataFrame, a dict of counts of what was dropped and the list of
group names in input order (including groups whose rows were all dropped, so they are reported with n 0).
Variant readers return columns chrom, pos, ref, alt, grp; the BED reader returns chrom, start, end, grp (0-based half-open, as BED)."""
import gzip
import pandas as pd

AUTOS = {str(i) for i in range(1, 23)}
BASES = set("ACGT")


def _open(path):
    with open(path, "rb") as f:
        magic = f.read(2)
    return gzip.open(path, "rt") if magic == b"\x1f\x8b" else open(path)   # plain gzip and bgzip


def norm_chrom(c):
    c = str(c).strip()
    return c[3:] if c[:3].lower() == "chr" else c


def trim(pos, ref, alt):
    """Remove the bases REF and ALT share at the end, then at the start, so that e.g. CA>TA (pos p) becomes C>T (pos p)
    and AC>AT (pos p) becomes C>T (pos p + 1). Returns (pos, ref, alt)."""
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref, alt = ref[:-1], alt[:-1]
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt, pos = ref[1:], alt[1:], pos + 1
    return pos, ref, alt


def read_vcf(path, group_info=None):
    """SNVs of a VCF (any number of samples; genotypes and INFO are ignored except the group key). Multiallelic records are split and
    alleles trimmed. group_info: INFO key whose value names the group (records without it go to group '.')."""
    rows = []; groups = {}
    n = dict(records=0, alleles=0, symbolic=0, not_snv=0, not_autosomal=0, bad_pos=0)
    with _open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            x = line.rstrip("\n").split("\t")
            if len(x) < 5:
                raise SystemExit(f"spex: {path}: line with fewer than 5 columns: {line[:80]!r}")
            n["records"] += 1
            chrom = norm_chrom(x[0]); ref = x[3].upper()
            grp = "all"
            if group_info:
                grp = "."
                if len(x) > 7:
                    for kv in x[7].split(";"):
                        k, _, v = kv.partition("=")
                        if k == group_info:
                            grp = v or "."; break
            groups[grp] = None                                   # every group is reported, also one whose records are all dropped
            try:
                pos0 = int(x[1])
            except ValueError:
                n["bad_pos"] += 1; continue
            for alt in x[4].upper().split(","):
                n["alleles"] += 1
                if alt in (".", "*") or alt.startswith("<") or "[" in alt or "]" in alt:
                    n["symbolic"] += 1; continue
                pos, r, a = trim(pos0, ref, alt)
                if len(r) != 1 or len(a) != 1 or r not in BASES or a not in BASES or r == a:
                    n["not_snv"] += 1; continue
                if chrom not in AUTOS:
                    n["not_autosomal"] += 1; continue
                rows.append((chrom, pos, r, a, grp))
    return pd.DataFrame(rows, columns=["chrom", "pos", "ref", "alt", "grp"]), n, list(groups)


def read_tsv(path, group_col=None):
    """TSV with a header and columns chrom, pos (1-based), ref, alt (+ group_col)."""
    v = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, comment=None)
    need = ["chrom", "pos", "ref", "alt"] + ([group_col] if group_col else [])
    miss = [c for c in need if c not in v.columns]
    if miss:
        raise SystemExit(f"spex: {path}: missing column(s) {', '.join(miss)} (need a header with chrom, pos, ref, alt)")
    v = pd.DataFrame(dict(chrom=v.chrom.map(norm_chrom), pos=pd.to_numeric(v.pos.str.strip(), errors="coerce"),
                          ref=v.ref.str.strip().str.upper(), alt=v.alt.str.strip().str.upper(),
                          grp=v[group_col].astype(str) if group_col else "all"))
    n = dict(records=len(v)); groups = list(dict.fromkeys(v.grp))
    ok = v.pos.notna() & (v.pos % 1 == 0) & (v.pos > 0); n["bad_pos"] = int((~ok).sum()); v = v[ok]
    snv = v.ref.isin(BASES) & v.alt.isin(BASES) & (v.ref != v.alt); n["not_snv"] = int((~snv).sum()); v = v[snv]
    au = v.chrom.isin(AUTOS); n["not_autosomal"] = int((~au).sum()); v = v[au]
    return v.assign(pos=v.pos.astype("int64")).reset_index(drop=True), n, groups


def read_bed(path, groups=False):
    """BED (0-based start, end exclusive). groups=True: the 4th column names the group; otherwise all regions form one set.
    Header, track and browser lines are skipped."""
    rows = []; grp_names = {}; n = dict(regions=0, not_autosomal=0, bad_interval=0)
    with _open(path) as f:
        for line in f:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            x = line.rstrip("\n").split("\t") if "\t" in line else line.split()
            if len(x) < 3 or (groups and len(x) < 4):
                raise SystemExit(f"spex: {path}: BED line with too few columns{' (need a 4th, name, column for --bed-groups)' if groups else ''}: {line[:80]!r}")
            n["regions"] += 1; grp_names[x[3] if groups else "all"] = None
            try:
                s, e = int(x[1]), int(x[2])
            except ValueError:
                n["bad_interval"] += 1; continue
            if s < 0 or e <= s:
                n["bad_interval"] += 1; continue
            c = norm_chrom(x[0])
            if c not in AUTOS:
                n["not_autosomal"] += 1; continue
            rows.append((c, s, e, x[3] if groups else "all"))
    return pd.DataFrame(rows, columns=["chrom", "start", "end", "grp"]), n, list(grp_names)
