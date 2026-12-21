"""Minimal readers for bigWig files and UCSC chain files (no pyBigWig / liftOver dependency).

read_bigwig(path) -> DataFrame chrom, start, end, value (0-based half-open), every data section in file order.
Format: UCSC bigWig (Kent et al. 2010): header, chromosome B+ tree, then zlib-compressed data sections from
fullDataOffset to fullIndexOffset, each with a 24-byte section header (bedGraph=1, varStep=2, fixedStep=3).

Chain(path).lift(chrom, pos) -> (chrom, pos, strand) arrays for 0-based positions; unmapped -> chrom None.
"""
import gzip
import struct
import zlib

import numpy as np
import pandas as pd

BW_MAGIC = 0x888FFC26


def _chroms(f, off):
    f.seek(off)
    magic, block, keysize, valsize, n, _ = struct.unpack("<IIIIQQ", f.read(32))
    assert magic == 0x78CA8C91, "bad B+ tree magic"
    out = {}

    def node(o):
        f.seek(o)
        leaf, _, cnt = struct.unpack("<BBH", f.read(4))
        items = [f.read(keysize + 8) for _ in range(cnt)]
        for it in items:
            key = it[:keysize].rstrip(b"\0").decode()
            if leaf:
                cid, size = struct.unpack("<II", it[keysize:])
                out[cid] = (key, size)
            else:
                node(struct.unpack("<Q", it[keysize:])[0])

    node(off + 32)
    return out


def read_bigwig(path):
    with open(path, "rb") as f:
        h = f.read(64)
        magic, ver, nzoom, ctree, data_off, index_off = struct.unpack("<IHHQQQ", h[:32])
        assert magic == BW_MAGIC, f"{path}: not a bigWig"
        uncomp = struct.unpack("<I", h[52:56])[0]
        chroms = _chroms(f, ctree)
        f.seek(data_off)
        nsec = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(index_off - data_off - 8)
    cs, ss, es, vs = [], [], [], []
    p = 0
    for _ in range(nsec):
        if uncomp:
            d = zlib.decompressobj()
            sec = d.decompress(raw[p:])
            p = len(raw) - len(d.unused_data)
        else:
            raise SystemExit("uncompressed bigWig not supported")
        cid, start, end, step, span, typ, _, cnt = struct.unpack("<IIIIIBBH", sec[:24])
        body = sec[24:]
        if typ == 1:
            a = np.frombuffer(body, dtype=np.dtype([("s", "<u4"), ("e", "<u4"), ("v", "<f4")]), count=cnt)
            st, en, va = a["s"].astype(np.int64), a["e"].astype(np.int64), a["v"]
        elif typ == 2:
            a = np.frombuffer(body, dtype=np.dtype([("s", "<u4"), ("v", "<f4")]), count=cnt)
            st = a["s"].astype(np.int64)
            en, va = st + span, a["v"]
        elif typ == 3:
            va = np.frombuffer(body, dtype="<f4", count=cnt)
            st = start + step * np.arange(cnt, dtype=np.int64)
            en = st + span
        else:
            raise SystemExit(f"bad section type {typ}")
        cs.append(np.full(cnt, cid, dtype=np.int32))
        ss.append(st)
        es.append(en)
        vs.append(va.astype(np.float64))
    assert p == len(raw), f"{path}: {len(raw) - p} trailing bytes after {nsec} sections"
    names = {k: v[0] for k, v in chroms.items()}
    cid = np.concatenate(cs)
    return pd.DataFrame({"chrom": pd.Series(cid).map(names).values, "start": np.concatenate(ss),
                         "end": np.concatenate(es), "value": np.concatenate(vs)})


class Chain:
    """Ungapped aligned blocks of a UCSC chain file, per target (from) chromosome."""

    def __init__(self, path):
        blocks = {}
        with gzip.open(path, "rt") as f:
            for line in f:
                x = line.split()
                if not x:
                    continue
                if x[0] == "chain":
                    tname, tstart = x[2], int(x[5])
                    qname, qsize, qstrand, qstart = x[7], int(x[8]), x[9], int(x[10])
                    t, q = tstart, qstart
                    continue
                size = int(x[0])
                blocks.setdefault(tname, []).append((t, t + size, q, qname, qsize, qstrand))
                if len(x) == 3:
                    t += size + int(x[1])
                    q += size + int(x[2])
        self.b = {}
        for c, bl in blocks.items():
            bl.sort()
            a = np.array([(s, e, q) for s, e, q, *_ in bl], dtype=np.int64)
            self.b[c] = (a[:, 0], a[:, 1], a[:, 2], np.array([r[3] for r in bl], dtype=object),
                         np.array([r[4] for r in bl]), np.array([r[5] for r in bl], dtype=object))

    def lift(self, chrom, pos):
        """0-based positions on one source chrom -> (chrom, pos, strand); chrom None where unmapped.
        Blocks of different chains can overlap on the source; the block with the greatest start <= pos is used,
        so a position covered only by a previous, longer block of another chain comes out unmapped."""
        pos = np.asarray(pos, dtype=np.int64)
        oc = np.full(len(pos), None, dtype=object)
        op = np.full(len(pos), -1, dtype=np.int64)
        ost = np.full(len(pos), None, dtype=object)
        if chrom not in self.b:
            return oc, op, ost
        s, e, q, qn, qs, qst = self.b[chrom]
        i = np.searchsorted(s, pos, side="right") - 1
        ok = (i >= 0) & (pos < e[np.clip(i, 0, None)])
        j = i[ok]
        off = pos[ok] - s[j]
        plus = qst[j] == "+"
        qp = np.where(plus, q[j] + off, qs[j] - 1 - (q[j] + off))
        oc[ok], op[ok], ost[ok] = qn[j], qp, qst[j]
        return oc, op, ost
