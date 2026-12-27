# -*- coding: utf-8 -*-
"""Re-decode the paper's Pinkas table (tab:pinkas) with beam width 4 instead of 12, so it matches every other experiment.

Same 9 models, LM (BYP + WikiGen char 6-gram, alpha 2.0, beta 6.0) and Pinkas test pages (266 lines) as diagnose_pinkas.py;
only the beam width changes. Reuses the cached log-probs (lm_byp/logprobs) -> CPU only. Also re-scores the stored beam-12 and
greedy predictions from pinkas_diagnosis/predictions.json as a check that the protocol reproduces the published numbers.

    python evaluation/pinkas_beam4.py
-> evaluation/pinkas_diagnosis/beam4.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import eval_lm_nohhd as E  # noqa: E402
import jiwer  # noqa: E402
from datasets import load_dataset  # noqa: E402
from diagnose_pinkas import GROUPS, ALPHA, BETA, OUT  # noqa: E402

if __name__ == "__main__":
    pk = load_dataset("cyttic/pinkas-hebrew-lines", split="train")
    tp = [i for i, s in enumerate(pk["orig_split"]) if s == "test"]; assert len(tp) == 266
    R = [pk["text"][i] for i in tp]; keep = [i for i, r in enumerate(R) if r.strip()]
    lm = E.charlm.CharKN.load(os.path.join(E.LMDIR, "exp38_char6_bygen.npz")); E.BEAM = 4
    old = json.load(open(os.path.join(OUT, "predictions.json")))

    def score(H):
        Rk, Hk = [R[i] for i in keep], [H[i] for i in keep]
        return {"cer": jiwer.cer(Rk, Hk), "wer": jiwer.wer(Rk, Hk)}

    per_model, res = {}, {}
    for g, ms in GROUPS.items():
        rows = {"greedy": [], "beam12": [], "beam4": []}
        for m in ms:
            L, chars = E.logprobs(m, pk, "pinkas"); L = [L[i] for i in tp]
            H4 = E.decode(L, chars, lm, ALPHA, BETA)
            s = {"greedy": score(old[f"{m}|pinkas"]["greedy"]), "beam12": score(old[f"{m}|pinkas"]["beam"]), "beam4": score(H4)}
            per_model[m] = s
            for k in rows: rows[k].append(s[k])
            print(m, {k: round(v["cer"] * 100, 2) for k, v in s.items()}, flush=True)
        res[g] = {k: {mt: (100 * st.mean(r[mt] for r in v), 100 * st.stdev(r[mt] for r in v)) for mt in ("cer", "wer")}
                  for k, v in rows.items()}

    json.dump({"protocol": {"lm": "exp38_char6_bygen", "alpha": ALPHA, "beta": BETA, "beam": 4, "lines": 266},
               "groups": res, "per_model": per_model}, open(os.path.join(OUT, "beam4.json"), "w"), indent=1)
    print("\n%-4s %-8s %18s %18s" % ("grp", "decoder", "CER %", "WER %"))
    for g, d in res.items():
        for k, v in d.items():
            print("%-4s %-8s %10.2f ± %5.2f %10.2f ± %5.2f" % (g, k, *v["cer"], *v["wer"]))
