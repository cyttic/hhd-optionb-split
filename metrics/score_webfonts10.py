"""Score the 20 single-font WebFonts datasets (10 fonts x BYP/LLMGen, render_webfonts10.py)
under the paper's unified protocol -- score_all.py's code, reference cache (ref_cache.npz,
HHD test) and constants, unchanged. Only the corpus list and output location differ, so the
paper's metrics_unified.json is not touched and the numbers are directly comparable to it.

Within a corpus the 10 datasets share row order, and the loader's seed-42 draw picks the same
row indices from each, so all 10 fonts are scored on the SAME 5,000 sentences -- metric
differences between fonts come from the font alone.

Usage (ml_env python), same as score_all.py:
  python score_webfonts10.py --shard i --nshards n     # parallel workers; resumable
  python score_webfonts10.py --merge                   # -> webfonts10/metrics_webfonts10.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_all as S  # noqa: E402

D = DATA
FONTS = ["anka", "ellinia", "ktavyad-medium", "ktavyad-bold", "gveretlevin",
         "nachlaot", "refoyl", "solitreo", "playpen", "danayad"]
S.CORPORA = {f"{c}/WF-{f}": f"{D}/heb_webfont_{f}_{c.lower()}"
             for c in ("BYP", "LLMGen") for f in FONTS}
# Some web fonts never leave an inter-word gap as wide as the HHD-calibrated threshold, so
# the word granularity yields 0 crops and sklearn raises on the empty array. Keep the
# paper's threshold (changing it would break comparability) and record that granularity
# as not measurable (NaN); report_webfonts10.py averages composites over what is present.
_score, _vendi_sd = S.score, S.vendi_sd
NAN_KEYS = ["Cover", "Dens", "Prec", "Vendi", "PairD", "A_dist", "clfAcc", "KID_mean", "KID_std"]


def _safe_score(cid, X, R):
    if len(X) < 2:
        print(f"[{cid}] only {len(X)} vectors at this granularity -- recorded as NaN", flush=True)
        return {"name": cid, "n": int(len(X)), **{k: float("nan") for k in NAN_KEYS}}
    return _score(cid, X, R)


S.score = _safe_score
S.vendi_sd = lambda X, reps=10: float("nan") if len(X) < 2 else _vendi_sd(X, reps)

OUT = os.path.join(HERE, "webfonts10")
S.PER_DIR = os.path.join(OUT, "metrics")
S.OUT_JSON = os.path.join(OUT, "metrics_webfonts10.json")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    assert os.path.exists(S.REF_CACHE), "reference cache missing -- run score_all.py --prep"
    S.merge() if a.merge else S.main(a.shard, a.nshards)
