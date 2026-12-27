# -*- coding: utf-8 -*-
"""HWD (Handwriting Distance; Pippi et al., BMVC 2023, arXiv:2310.20316) of the paper's synthetic datasets against the HHD
Option-B test set.

Reimplements the official score of github.com/aimagelab/HWD (commit eabb5b5, hwd/scores.py HWDScore):
  * backbone  VGG16 trained to classify the 10,400 fonts of Font^2 (VGG16_class_10400.pth), conv part only, no pooling head;
  * transform RGB -> PaddingSquareHeight (pad narrow images to a square with white) -> resize to height 32 (NEAREST) -> ToTensor
              (values in [0,1], no normalization);
  * features  one 512-d vector per 32-px column of the line (feature map 1 x floor(W/32)); batch size 1 (the official setting);
  * distance  Euclidean distance between the mean feature vectors of the two sets (one "author" per set).
Samples: identical to the DINOv2 metrics -- 5,000 lines per dataset (seed 42, metrics/score_all.py loaders); the
reference is all 955 lines of the HHD Option-B test set.

    python metrics/score_hwd.py            # resumable; per-set mean vectors cached in metrics/hwd/
    python metrics/score_hwd.py --corr     # rank correlations with CER / WER -> metrics/hwd/hwd_results.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import json, os, sys, time

import numpy as np
import torch
from PIL import Image
from torchvision import models
from torchvision.transforms.functional import to_tensor

import score_all as S  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "hwd"); os.makedirs(OUT, exist_ok=True)
URL = "https://github.com/aimagelab/font_square/releases/download/VGG-16/VGG16_class_10400.pth"
D = DATA; PQ = f"{D}/hhd_optionb_parquet"
GLYPH = {"webfonts10mix": "Machine", "human10uni": "Unigrams", "human10uninoaug": "Unigrams", "human10bi": "Bigrams"}

SETS = {"HHD-optionb-train": f"{PQ}/train-00000-of-00001.parquet"}
for c, C in (("byp", "BYP"), ("llmgen", "WikiGen")):
    for s in ("webfonts10mix", "human10uni", "human10bi"):                       # unfitted 250K (paper: tab:results_250K)
        SETS[f"unfitted|{C}|{GLYPH[s]}|250K"] = f"{D}/_exp39_unfitted_5k/heb_{s}_{c}_5k"
    for s in ("webfonts10mix", "human10uninoaug", "human10bi"):                  # fitted, three sizes
        for n in ("250k", "100k", "50k"):
            SETS[f"fitted|{C}|{GLYPH[s]}|{n.upper()}"] = f"{D}/heb_{s}_hhdgeom_{c}_{n}"

# CER / WER (%) of the models trained on each set, as printed in manuscript-v5 (tab:results_250K, tab:results_sizes)
ERR = {
    "unfitted|BYP|Machine|250K": (39.42, 95.96), "unfitted|BYP|Unigrams|250K": (45.77, 99.19), "unfitted|BYP|Bigrams|250K": (41.66, 86.61),
    "unfitted|WikiGen|Machine|250K": (36.50, 87.03), "unfitted|WikiGen|Unigrams|250K": (42.12, 95.38), "unfitted|WikiGen|Bigrams|250K": (38.62, 82.79),
    "fitted|BYP|Machine|250K": (31.15, 81.98), "fitted|BYP|Machine|100K": (33.22, 81.18), "fitted|BYP|Machine|50K": (32.85, 79.97),
    "fitted|BYP|Unigrams|250K": (32.33, 93.78), "fitted|BYP|Unigrams|100K": (32.62, 87.60), "fitted|BYP|Unigrams|50K": (33.02, 85.09),
    "fitted|BYP|Bigrams|250K": (25.07, 76.16), "fitted|BYP|Bigrams|100K": (23.38, 70.41), "fitted|BYP|Bigrams|50K": (25.23, 70.71),
    "fitted|WikiGen|Machine|250K": (28.05, 73.49), "fitted|WikiGen|Machine|100K": (27.81, 74.41), "fitted|WikiGen|Machine|50K": (27.77, 75.15),
    "fitted|WikiGen|Unigrams|250K": (29.90, 85.95), "fitted|WikiGen|Unigrams|100K": (28.51, 75.19), "fitted|WikiGen|Unigrams|50K": (28.32, 78.12),
    "fitted|WikiGen|Bigrams|250K": (22.77, 66.32), "fitted|WikiGen|Bigrams|100K": (22.15, 64.74), "fitted|WikiGen|Bigrams|50K": (22.02, 64.40),
}


def transform(img):                                   # = HWDScore transforms: PaddingSquareHeight, ResizeHeight(32), ToTensor
    img = img.convert("RGB"); w, h = img.size
    if w < h:
        pl = (h - w) // 2; canvas = Image.new("RGB", (h, h), "white"); canvas.paste(img, (pl, 0)); img = canvas; w = h
    img = img.resize((int(32 * w / h), 32), Image.NEAREST)
    return to_tensor(img)


def load_backbone(device):
    m = models.vgg16(num_classes=10400)
    m.load_state_dict(torch.hub.load_state_dict_from_url(URL, progress=False, map_location="cpu"))
    return m.features.eval().to(device)


@torch.inference_mode()
def mean_features(net, images, device):
    """Mean of the per-column 512-d features over all images (official HWD with batch size 1)."""
    tot, n = torch.zeros(512, dtype=torch.float64), 0
    for im in images:
        x = transform(im).unsqueeze(0).to(device)
        f = net(x)                                    # (1, 512, 1, floor(W/32))
        k = int(x.shape[3] // 32) * int(x.shape[2] // 32)
        f = f.permute(0, 3, 2, 1).reshape(-1, 512)[:k]   # official AdjustDims (swap C<->W) + padding mask
        tot += f.double().sum(0).cpu(); n += f.shape[0]
    return (tot / n).numpy(), n


def lines_of(path):
    return (S.load_parquet_lines(path, S.N_LINES) if path.endswith(".parquet")
            else S.load_corpus_with_text(path, S.N_LINES, seed=S.SEED))


def compute():
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net = load_backbone(dev)
    ref_f = os.path.join(OUT, "_reference.npz")
    if not os.path.exists(ref_f):
        ref = S.load_parquet_lines(f"{PQ}/test-00000-of-00001.parquet"); assert len(ref) == 955
        mu, n = mean_features(net, [r["image"] for r in ref], dev); np.savez(ref_f, mu=mu, n=n, lines=len(ref))
    mu_ref = np.load(ref_f)["mu"]
    for key, path in SETS.items():
        f = os.path.join(OUT, key.replace("|", "__") + ".npz")
        if os.path.exists(f): continue
        t0 = time.time(); L = lines_of(path)
        mu, n = mean_features(net, [r["image"] for r in L], dev)
        np.savez(f, mu=mu, n=n, lines=len(L))
        print(f"{key:36s} lines {len(L)}  cols {n}  HWD {np.linalg.norm(mu - mu_ref):.4f}  {time.time()-t0:.0f}s", flush=True)


def correlations():
    from scipy.stats import spearmanr, kendalltau
    mu_ref = np.load(os.path.join(OUT, "_reference.npz"))["mu"]
    hwd = {k: float(np.linalg.norm(np.load(os.path.join(OUT, k.replace("|", "__") + ".npz"))["mu"] - mu_ref)) for k in SETS}
    groups = {"unfitted_250K": [k for k in ERR if k.startswith("unfitted")],
              "fitted_250K": [k for k in ERR if k.startswith("fitted") and k.endswith("250K")],
              "fitted_all18": [k for k in ERR if k.startswith("fitted")]}
    corr = {}
    for g, ks in groups.items():
        x = [hwd[k] for k in ks]
        for j, e in enumerate(("CER", "WER")):
            y = [ERR[k][j] for k in ks]; r, p = spearmanr(x, y); t, _ = kendalltau(x, y)
            corr[f"{g}|{e}"] = {"rho": r, "p": p, "tau": t, "n": len(ks)}
    json.dump({"hwd": hwd, "correlations": corr, "reference": "HHD Option-B test, 955 lines",
               "protocol": "official HWD (aimagelab/HWD eabb5b5): VGG16 Font^2, height 32, batch 1, Euclidean of mean features"},
              open(os.path.join(OUT, "hwd_results.json"), "w"), indent=1)
    for k in SETS: print(f"{k:36s} {hwd[k]:.4f}")
    for k, v in corr.items(): print(f"{k:20s} rho {v['rho']:+.4f}  p {v['p']:.4f}  tau {v['tau']:+.4f}  (n={v['n']})")


if __name__ == "__main__":
    correlations() if "--corr" in sys.argv else compute()
