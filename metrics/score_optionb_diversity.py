"""Data-quality metrics of the 18 size-ablation sets against the NEW HHD reference (Option-B test, 955 lines,
cyttic/hhd-optionb-split). Same code and constants as score_exp39_diversity.py / metrics/score_all.py; only the reference
(Option-B test; gap threshold calibrated on 300 Option-B train lines) and the output location differ. HHD-optionb-train = the reference row.

Usage (ml_env python):
  python metrics/score_optionb_diversity.py --shard i --nshards n     # resumable
  python metrics/score_optionb_diversity.py --merge                   # -> metrics/optionb/metrics_optionb.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import os
import sys

import score_all as S  # noqa: E402
import score_webfonts10  # noqa: E402,F401  (installs the NaN-safe score for empty granularities)

D = DATA
PQ = f"{D}/hhd_optionb_parquet"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "optionb")
S.HHD = PQ
S.CORPORA = {"HHD-optionb-train": f"{PQ}/train-00000-of-00001.parquet"}
for c, C in (("byp", "BYP"), ("llmgen", "LLMGen")):
    for s in ("webfonts10mix", "human10uninoaug", "human10bi"):
        for n in ("50k", "100k", "250k"):
            S.CORPORA[f"{C}/{s}-hhdgeom{'' if n == '250k' else '-' + n}"] = f"{D}/heb_{s}_hhdgeom_{c}_{n}"
S.PER_DIR = os.path.join(OUT, "metrics")
S.OUT_JSON = os.path.join(OUT, "metrics_optionb.json")
S.REF_CACHE = os.path.join(OUT, "ref_cache_optionb.npz")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(f"{PQ}/test-00000-of-00001.parquet"):
        from datasets import load_from_disk
        dd = load_from_disk(f"{D}/hhd_optionb_split"); os.makedirs(PQ, exist_ok=True)
        for sp in ("train", "test"): dd[sp].select_columns(["image", "text"]).to_parquet(f"{PQ}/{sp}-00000-of-00001.parquet")
    missing = [p for p in S.CORPORA.values() if not os.path.exists(p)]; assert not missing, missing
    S.merge() if a.merge else S.main(a.shard, a.nshards)
