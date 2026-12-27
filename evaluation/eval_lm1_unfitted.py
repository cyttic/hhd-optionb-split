# -*- coding: utf-8 -*-
"""exp39: re-decode the 6 UNFITTED 250k models (WebFonts mix / human unigram / human bigram x BYP / LLMGen) on HHD TEST with LM1
(LM1 for all reported results; the fitted models are already in lm_nohhd/results.csv, no recompute).
LM1 = exp38_char6_bygen (Ben-Yehuda + DictaGen, no HHD text), alpha 2.0 beta 6.0 = its HHD-dev choice in eval_lm_nohhd.py; beam 4,
the search of eval_lm_nohhd.py. Check: greedy and beam 4 + HHD LM (2.0 / 6.0) must reproduce the notebooks' results.json.

    python evaluation/eval_lm1_unfitted.py
-> evaluation/lm_nohhd/unfitted_lm1.json, evaluation/lm_nohhd/unfitted_lm1.csv
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import json, os, sys

from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_lm_nohhd as E  # noqa: E402

MODELS = [f"cyttic/exp39-ctc-{s}-{c}" for s in ("webfonts10mix", "human10uni", "human10bi") for c in ("byp", "llmgen")]
LMS = {"hhd_lm_2.0_6.0": ("hhdfull", 2.0, 6.0), "lm1_bygen_2.0_6.0": ("bygen", 2.0, 6.0)}

if __name__ == "__main__":
    test = E.splits()["test"]; R = list(test["text"]); res = {"beam": E.BEAM, "lm1": "exp38_char6_bygen", "test": {}, "notebook": {}}
    lms = {k: E.charlm.CharKN.load(os.path.join(E.LMDIR, f"exp38_char6_{v}.npz")) for k, (v, _, _) in LMS.items()}
    for m in MODELS:
        L, chars = E.logprobs(m, test, "test"); r = {"greedy": E.scores(R, [E.greedy(lp, n, chars) for lp, n in L])}
        for k, (_, a, b) in LMS.items():
            r[k] = E.scores(R, E.decode(L, chars, lms[k], a, b))
        nb = json.load(open(hf_hub_download(m, "results.json")))["final"]["test_decoding"]
        res["test"][m] = r; res["notebook"][m] = {"greedy": nb["greedy (no LM)"]["cer"], "beam4_hhd": nb["beam 4 + LM (alpha 2.0, beta 6.0)"]["cer"]}
        print(f"{m}: greedy {100 * r['greedy']['cer']:.2f} (notebook {100 * res['notebook'][m]['greedy']:.2f}) | b4 HHD LM {100 * r['hhd_lm_2.0_6.0']['cer']:.2f} "
              f"(notebook {100 * res['notebook'][m]['beam4_hhd']:.2f}) | b4 LM1 {100 * r['lm1_bygen_2.0_6.0']['cer']:.2f}", flush=True)
        json.dump(res, open(os.path.join(E.OUT, "unfitted_lm1.json"), "w"), indent=1)
    cols = ["greedy", *LMS]
    with open(os.path.join(E.OUT, "unfitted_lm1.csv"), "w") as f:
        f.write("model," + ",".join(f"{c}_cer,{c}_cer_nopunct,{c}_wer" for c in cols) + "\n")
        for m in MODELS:
            f.write(m.split("/")[1] + "," + ",".join(f"{res['test'][m][c]['cer']*100:.2f},{res['test'][m][c]['cer_nopunct']*100:.2f},{res['test'][m][c]['wer']*100:.2f}" for c in cols) + "\n")
    print(open(os.path.join(E.OUT, "unfitted_lm1.csv")).read())
