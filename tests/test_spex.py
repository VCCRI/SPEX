"""Tests of the spex tool on a small synthetic data set (no download needed): python -m pytest tests/"""
import os
import numpy as np
import pandas as pd
import pytest
from spex import core, inputs, cli


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(1)
    for c in range(1, 23):
        pos = np.arange(1_000_000, 11_000_000, 1000)                         # 10,000 SNVs over 10 blocks per chromosome
        x = pd.DataFrame(dict(pos=pos.astype(np.int32), ref="C", alt="T", phat=np.float32(0.5),
                              s1=rng.random(len(pos)) < 0.5, pass_=True)).rename(columns={"pass_": "pass"})
        x.loc[x.pos == 1_005_000, "pass"] = False
        x.to_parquet(core.data_file(str(d), c), index=False)
    return str(d)


def test_trim():
    assert inputs.trim(100, "CA", "TA") == (100, "C", "T")
    assert inputs.trim(100, "AC", "AT") == (101, "C", "T")
    assert inputs.trim(100, "ACG", "ATG") == (101, "C", "T")
    assert inputs.trim(100, "A", "AT") == (100, "A", "AT")              # insertion stays an indel


def test_read_vcf(tmp_path):
    f = tmp_path / "q.vcf"
    f.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                 "chr1\t1001000\t.\tC\tT,CA\t.\t.\tG=a\n"            # SNV + indel
                 "1\t1001999\t.\tAC\tAT\t.\t.\tG=b\n"                # padded SNV at 1002000
                 "1\t1003000\t.\tC\t<DEL>\t.\t.\tG=c\n"              # symbolic only: group c reported with n 0
                 "X\t5\t.\tA\tG\t.\t.\tG=a\n")
    v, n, groups = inputs.read_vcf(str(f), "G")
    assert v[["chrom", "pos", "ref", "alt", "grp"]].values.tolist() == [["1", 1001000, "C", "T", "a"], ["1", 1002000, "C", "T", "b"]]
    assert n["not_snv"] == 1 and n["symbolic"] == 1 and n["not_autosomal"] == 1 and groups == ["a", "b", "c"]


def test_bed_boundaries(tmp_path, data_dir):
    f = tmp_path / "r.bed"
    f.write_text("1\t1000999\t1001000\tin\n1\t1001000\t1001001\tout\nchr1\t1000999\t1002000\tin\n")
    b, n, groups = inputs.read_bed(str(f), groups=True)
    d, _ = core.lookup_regions(b, data_dir)
    assert sorted(d[d.grp == "in"].pos) == [1001000, 1002000] and (d.grp == "out").sum() == 0   # overlap counted once


def test_caps_matches_direct(data_dir):
    v = pd.DataFrame(dict(chrom="2", pos=np.arange(1_000_000, 11_000_000, 1000), ref="C", alt="T", grp="all"))
    d, n = core.lookup_variants(v, data_dir)
    T, nfail = core.caps_table(d, ["all", "empty"])
    x = pd.read_parquet(core.data_file(data_dir, 2)); x = x[x["pass"]]
    assert nfail == 1 and T.n[0] == len(x) == 9999
    assert T.caps[0] == pytest.approx((x.s1.astype(float) - x.phat).mean())
    assert T.lo[0] < T.caps[0] < T.hi[0] and T.blocks[0] == 10 and T.n[1] == 0


def test_cli_tsv(tmp_path, data_dir):
    q = tmp_path / "q.tsv"; o = tmp_path / "o.tsv"
    q.write_text("chrom\tpos\tref\talt\tg\nchr3\t1001000\tC\tT\tA\n3\t1001000\tG\tA\tA\n3\t1001500\tC\tT\tB\n")
    cli.main(["score", "--tsv", str(q), "--group-col", "g", "--data", data_dir, "-o", str(o)])
    T = pd.read_csv(o, sep="\t")
    assert T.group.tolist() == ["A", "B"] and T.n.tolist() == [1, 0]
