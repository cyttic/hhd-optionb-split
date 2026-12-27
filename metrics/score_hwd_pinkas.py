# -*- coding: utf-8 -*-
"""HWD with the Pinkas TEST pages (266 lines) as the reference.

Same protocol and same candidate samples as score_hwd.py (official HWD: VGG16 Font^2, height 32, batch 1, Euclidean
distance of mean per-column features) and the same candidates as score_pinkas_ref_metrics.py: real HHD (Option-B train)
and the six fitted 50K synthetic sets. The candidates' mean feature vectors are reused from metrics/hwd/*.npz (computed on
the same 5,000-line samples), so only the Pinkas reference is new.

    python metrics/score_hwd_pinkas.py
-> metrics/hwd/_reference_pinkas.npz, metrics/hwd/hwd_pinkas_results.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import json, os

import numpy as np
import torch

import score_hwd as H

PINKAS_TEST = (DATA + "/pinkas_ref_parquet/test-00000-of-00001.parquet")
CANDIDATES = ["HHD-optionb-train"] + [f"fitted|{C}|{g}|50K" for C in ("BYP", "WikiGen") for g in ("Machine", "Unigrams", "Bigrams")]


def main():
    ref_f = os.path.join(H.OUT, "_reference_pinkas.npz")
    if not os.path.exists(ref_f):
        dev = "cuda" if torch.cuda.is_available() else "cpu"; net = H.load_backbone(dev)
        ref = H.S.load_parquet_lines(PINKAS_TEST); assert len(ref) == 266, len(ref)
        mu, n = H.mean_features(net, [r["image"] for r in ref], dev); np.savez(ref_f, mu=mu, n=n, lines=len(ref))
    mu_ref = np.load(ref_f)["mu"]
    hwd_hhd = json.load(open(os.path.join(H.OUT, "hwd_results.json")))["hwd"]
    out = {}
    for k in CANDIDATES:
        d = np.load(os.path.join(H.OUT, k.replace("|", "__") + ".npz"))
        out[k] = float(np.linalg.norm(d["mu"] - mu_ref))
        print(f"{k:28s} lines {int(d['lines']):5d}  HWD->Pinkas {out[k]:.4f}   (HWD->HHD {hwd_hhd[k]:.4f})")
    json.dump({"hwd_to_pinkas_test": out, "reference": "Pinkas test pages, 266 lines",
               "protocol": "official HWD (aimagelab/HWD eabb5b5): VGG16 Font^2, height 32, batch 1, Euclidean of mean features",
               "candidates": "same 5,000-line samples as score_hwd.py / tab:pinkas-metrics"},
              open(os.path.join(H.OUT, "hwd_pinkas_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
