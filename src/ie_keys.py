"""Integer keys for Findlay-style contexts. Level k (1..5) = +-k flanking bases (k = 1 'dinucleotide' parent ... k = 5 'hexanucleotide').
key_k = ((((flank_code_k * 6 + chg) * 4 + mcat) * 2 + dnase) * 2 + h3k9) * 2 + island   (island 0 for arm a)."""
import numpy as np
BASE = np.full(256, -1, np.int64); BASE[ord("A")], BASE[ord("C")], BASE[ord("G")], BASE[ord("T")] = 0, 1, 2, 3
MC = {"N": 0, "L": 1, "M": 2, "H": 3}
def chg_code(ref, alt):
    r = (ref == "C").astype(np.int64)            # ref A -> 0, C -> 1
    a = BASE[np.frombuffer(alt.astype("S1").tobytes(), np.uint8)]
    order = np.where(r == 0, np.searchsorted([1, 2, 3], a), np.searchsorted([0, 2, 3], a))   # alt index among the 3 non-ref bases
    return r * 3 + order
def flank_codes(ctx, k):
    W = np.frombuffer(ctx.astype("S11").tobytes(), np.uint8).reshape(-1, 11)
    cols = [5 + o for o in range(-k, k + 1) if o != 0]
    code = np.zeros(len(ctx), np.int64)
    for c in cols: code = code * 4 + BASE[W[:, c]]
    return code
def keys(ctx, ref, alt, mcat, dnase, h3k9, island, levels=(1, 2, 3, 4, 5)):
    chg = chg_code(ref, alt); mc = np.vectorize(MC.get, otypes=[np.int64])(mcat) if mcat.dtype == object or mcat.dtype.kind == "U" else mcat
    tail = (((chg * 4 + mc) * 2 + dnase.astype(np.int64)) * 2 + h3k9.astype(np.int64)) * 2 + island.astype(np.int64)
    return {k: flank_codes(ctx, k) * (6 * 4 * 8) + tail for k in levels}
