"""Pinkas-reference data-quality metrics (out-of-domain analysis): the paper's training-free metrics, computed exactly as for the
Option-B HHD reference (score_optionb_diversity.py / metrics/score_all.py), but with the Pinkas TEST pages (266 lines) as the
reference and the gap threshold calibrated on 300 Pinkas TRAIN-page lines. Candidates: real HHD (Option-B train) and the 50k fitted
synthetic sets of both corpora. Compare with metrics/optionb/metrics/*.json (same candidates, HHD reference).

    python metrics/score_pinkas_ref_metrics.py            # resumable
    python metrics/score_pinkas_ref_metrics.py --merge
-> metrics/pinkas_diagnosis/metrics/*.json, metrics/pinkas_diagnosis/metrics_pinkasref.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import os, sys

import score_all as S  # noqa: E402
import score_webfonts10  # noqa: E402,F401

D = DATA
PQ = f"{D}/pinkas_ref_parquet"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pinkas_diagnosis")
S.HHD = PQ
S.CORPORA = {"HHD-optionb-train": f"{D}/hhd_optionb_parquet/train-00000-of-00001.parquet"}
for c, C in (("byp", "BYP"), ("llmgen", "LLMGen")):
    for s in ("webfonts10mix", "human10uninoaug", "human10bi"):
        S.CORPORA[f"{C}/{s}-hhdgeom-50k"] = f"{D}/heb_{s}_hhdgeom_{c}_50k"
S.PER_DIR = os.path.join(OUT, "metrics")
S.OUT_JSON = os.path.join(OUT, "metrics_pinkasref.json")
S.REF_CACHE = os.path.join(OUT, "ref_cache_pinkas.npz")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--merge", action="store_true"); a = ap.parse_args()
    if not os.path.exists(f"{PQ}/test-00000-of-00001.parquet"):
        from datasets import load_dataset
        pk = load_dataset("cyttic/pinkas-hebrew-lines", split="train"); os.makedirs(PQ, exist_ok=True)
        for sp in ("train", "test"):
            pk.filter(lambda s: s == sp, input_columns="orig_split").select_columns(["image", "text"]).to_parquet(f"{PQ}/{sp}-00000-of-00001.parquet")
    missing = [p for p in S.CORPORA.values() if not os.path.exists(p)]; assert not missing, missing
    S.merge() if a.merge else S.main(0, 1)
