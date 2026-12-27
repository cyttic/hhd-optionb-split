# -*- coding: utf-8 -*-
"""The 18 synthetic-only size-ablation models ({machine, unigram (noaug), bigram} x {BYP, DictaGen} x {50k, 100k, 250k},
fitted to HHD geometry) re-evaluated on the NEW paragraph- and writer-disjoint HHD test (cyttic/hhd-optionb-split, 955 lines; built by
split/build_optionb.py). No retraining. Same LM and decoding as before: LM1 (exp38_char6_bygen, alpha 2.0, beta 6.0), greedy + beam 4.

    python evaluation/eval_optionb_synth.py [model ...]     # merged into the existing json
-> evaluation/optionb/synth_optionb.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import json, multiprocessing as mp, os, sys

from datasets import load_from_disk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_lm_nohhd as E  # noqa: E402

SETS, CORPORA, SIZES = ("webfonts10mix", "human10uninoaug", "human10bi"), ("byp", "llmgen"), ("-50k", "-100k", "")
MODELS = [f"cyttic/exp39-ctc-{s}-hhdgeom-{c}{n}" for s in SETS for c in CORPORA for n in SIZES]
LM, ALPHA, BETA = "bygen", 2.0, 6.0
OUT = os.path.join(E.HERE, "optionb"); os.makedirs(OUT, exist_ok=True)

if __name__ == "__main__":
    test = load_from_disk((DATA + "/hhd_optionb_split"))["test"]; R = list(test["text"]); assert len(R) == 955
    OUTF = os.path.join(OUT, "synth_optionb.json"); res = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
    if sys.argv[1:]: MODELS = sys.argv[1:]
    E.G["lm"] = E.charlm.CharKN.load(os.path.join(E.LMDIR, f"exp38_char6_{LM}.npz")); E.BEAM = 4
    for m in MODELS:
        L, chars = E.logprobs(m, test, "optionb_test"); E.G["chars"] = chars
        r = {"greedy": E.scores(R, [E.greedy(lp, n, chars) for lp, n in L])}
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            r[f"beam4_lm1_{LM}_{ALPHA}_{BETA}"] = E.scores(R, pool.map(E.beam_search, [(lp, n, ALPHA, BETA) for lp, n in L], chunksize=8))
        res[m] = r
        print(m, {k: (round(100 * v["cer"], 2), round(100 * v["wer"], 2)) for k, v in r.items()}, flush=True)
        json.dump(res, open(OUTF, "w"), indent=1)
