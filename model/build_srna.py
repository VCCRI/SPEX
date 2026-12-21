#!/usr/bin/env python3
"""Adds srna (small RNA gene cell, srna_cells.py) to work/feat11ss_x/chrN.parquet (the sample files have no dbc7 and are not scored with V1ss), in place (tmp + rename).

  build_srna.py CHROM
"""
import os
import sys

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

import srna_cells

os.chdir(os.path.dirname(os.path.abspath(__file__)))
c = f"chr{int(sys.argv[1])}"
for kind in ("",):
    fp = f"work/feat11ss_x/{kind}{c}.parquet"
    pf = pq.ParquetFile(fp)
    assert "srna" not in pf.schema_arrow.names, fp
    wr, n, cnt = None, 0, np.zeros(5, np.int64)
    for b in pf.iter_batches(batch_size=5_000_000):
        s = srna_cells.cells(c, b.column("pos").to_numpy().astype(np.int64))
        cnt += np.bincount(s, minlength=5)
        tb = pa.Table.from_batches([b]).append_column("srna", pa.array(s))
        if wr is None:
            wr = pq.ParquetWriter(fp + ".tmp", tb.schema, compression="zstd")
        wr.write_table(tb, row_group_size=2_000_000)
        n += b.num_rows
    wr.close()
    assert n == pf.metadata.num_rows
    os.replace(fp + ".tmp", fp)
    print(c, kind or "full", n, "rows; srna counts", cnt.tolist(), flush=True)
