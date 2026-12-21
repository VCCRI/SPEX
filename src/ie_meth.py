"""gnomAD methylation BED levels for CpG transitions, used in every model.
Score 0 -> L, 1-5 -> M, >= 6 -> H; looked up at pos - 1 (BED 0-based start); CpG transitions without a BED row keep our mcat (flagged).
Non-CpG-transition SNVs get 'N'."""
import numpy as np, pandas as pd
from ie_common import DATA
_MB = {}
def bed_levels(ch):
    if not _MB:
        m = pd.read_csv(f"{DATA}/methylation.bed", sep="\t", header=None, usecols=[0, 1, 3], names=["c", "s", "score"], dtype={"c": str})
        m["c"] = m.c.str.replace("chr", ""); m["lv"] = np.where(m.score == 0, "L", np.where(m.score <= 5, "M", "H"))
        for c, g in m.groupby("c"): _MB[c] = g.set_index("s").lv
    return _MB.get(ch)
def mbed(pos, mcat, ch):
    """pos (1-based), mcat (ext column: 'N' for non-CpG-ti, else our L/M/H) -> (BED level array, bed_missing bool array)"""
    mcat = np.asarray(mcat, dtype=object); cpgti = mcat != "N"; mb = bed_levels(ch)
    bl = mb.reindex(np.asarray(pos) - 1).to_numpy() if mb is not None else np.full(len(mcat), np.nan, object)
    miss = cpgti & pd.isna(bl)
    return np.where(cpgti, np.where(pd.isna(bl), mcat, bl), "N").astype(object), miss
