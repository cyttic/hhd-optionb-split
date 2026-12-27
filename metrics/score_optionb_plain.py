"""Data-quality metrics of the 6 UNFITTED ('plain') exp39 sets -- the ones in the paper's tab:dataset_metrics -- against the
writer- and text-disjoint HHD reference (Option-B test, 955 lines). Same code/constants as score_optionb_diversity.py; the
plain sets are the same 5,000 seed-42 rows as in score_exp39_diversity.py. HHD-optionb-train = the real reference row.

Usage (ml_env python):
  python metrics/score_optionb_plain.py --shard i --nshards n
  python metrics/score_optionb_plain.py --merge          # -> metrics/optionb_plain/metrics_optionb_plain.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import os
import sys

import score_all as S  # noqa: E402
import score_webfonts10  # noqa: E402,F401

D = DATA
PQ = f"{D}/hhd_optionb_parquet"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "optionb_plain")
S.HHD = PQ
S.CORPORA = {"HHD-optionb-train": f"{PQ}/train-00000-of-00001.parquet"}
for c, C in (("byp", "BYP"), ("llmgen", "LLMGen")):
    for s in ("webfonts10mix", "human10uni", "human10bi"):
        S.CORPORA[f"{C}/{s}-plain"] = f"{D}/_exp39_unfitted_5k/heb_{s}_{c}_5k"
S.PER_DIR = os.path.join(OUT, "metrics")
S.OUT_JSON = os.path.join(OUT, "metrics_optionb_plain.json")
S.REF_CACHE = os.path.join(HERE, "optionb", "ref_cache_optionb.npz")   # same Option-B reference as the fitted sets

if __name__ == "__main__":
    import argparse, shutil
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    os.makedirs(S.PER_DIR, exist_ok=True)
    src = os.path.join(HERE, "optionb", "metrics")   # HHD-optionb-train already scored with the identical protocol
    for f in os.listdir(src):
        if f.startswith("HHD-optionb-train") and not os.path.exists(os.path.join(S.PER_DIR, f)):
            shutil.copy(os.path.join(src, f), S.PER_DIR)
    missing = [p for p in S.CORPORA.values() if not os.path.exists(p)]; assert not missing, missing
    assert os.path.exists(S.REF_CACHE)
    S.merge() if a.merge else S.main(a.shard, a.nshards)
