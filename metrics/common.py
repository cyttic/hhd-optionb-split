"""Shared infra for the granularity-of-diversity-metrics experiment.
Reuses compare_datasets.py's otsu_binarize/patches/vendi/mean_pairwise/coverage_density/a_distance.

CONVENTION (fixed 2026-09-04): every individual score_*.py script in this directory sets its
own N (patch/word/line line-count, = 2000) and N_LINES_VIT (vit-token line-count) constants.
Most historic scripts still have N_LINES_VIT = 100 -- this is an undersampling bug, not a
deliberate choice. A 100-line draw for vit-token is noisy enough to flip the sign of a
diversity-gap comparison between two corpora (confirmed on Bigram-5-BY vs Bigram-6-BY: the
100-line vit-token Vendi gap was +0.97, the entire driver of an apparent composite z-Vendi
difference; a 2000-line re-draw gave -0.03). When writing or re-running any vit-token scoring,
set N_LINES_VIT = N (2000), matching the other granularities -- TOKEN_CAP (6000) is fine as
the final subsample size, it's only the pool it's drawn from that needs to be bigger. See
memory note vit-token-sample-size-bug.
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import sys, os, glob, io, random
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch

from compare_datasets import otsu_binarize, patches, vendi, mean_pairwise, coverage_density, a_distance, kid

DEVICE = "cuda:0"
SEED = 42
ENCODER_NAME = "vit_small_patch14_dinov2.lvd142m"

CORPORA = {}   # set by the score_*.py entry points
MATAN_PARQUET = (DATA + "/hhd_parquet/test-00000-of-00001.parquet")
MATAN_PAIRS_DIR = (DATA + "/hhd_lines/train_pairs")

CACHE_DIR = (REPO + "/metrics/cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def load_corpus_with_text(spec, n, seed=SEED):
    """Like compare_datasets.load_images but keeps text + a stable line-index and shuffled-file order recorded."""
    files = sorted(glob.glob(os.path.join(spec, "*.parquet")))
    assert files, f"no parquet under {spec}"
    rng = random.Random(seed)
    rng.shuffle(files)
    per = max(1, n // min(len(files), 8)) + 1
    out = []
    for f in files[:8]:
        df = pd.read_parquet(f, columns=["image", "text"])
        idx = list(range(len(df))); rng.shuffle(idx)
        for i in idx[:per]:
            cell = df["image"].iloc[i]
            b = cell["bytes"] if isinstance(cell, dict) else cell
            try:
                im = Image.open(io.BytesIO(b)).convert("L")
                out.append({"image": im, "text": str(df["text"].iloc[i])})
            except Exception:
                pass
            if len(out) >= n: break
        if len(out) >= n: break
    return out[:n]


def load_matan_pairs_with_text(n, seed=SEED):
    """Real target line images + labels, from the .png/.gt.txt sidecar dir (parquet has no text)."""
    pngs = sorted(glob.glob(os.path.join(MATAN_PAIRS_DIR, "*.png")))
    rng = random.Random(seed); rng.shuffle(pngs)
    out = []
    for p in pngs:
        gt = os.path.splitext(p)[0] + ".gt.txt"
        if not os.path.exists(gt):
            continue
        try:
            im = Image.open(p).convert("L")
            txt = open(gt, encoding="utf-8").read().strip()
            out.append({"image": im, "text": txt})
        except Exception:
            pass
        if len(out) >= n: break
    return out[:n]


def load_matan_ref_images(n, seed=SEED):
    """Real target for scoring against (the CORRECT verified reference: test parquet, image-only)."""
    from compare_datasets import load_images
    return load_images(MATAN_PARQUET, n, seed=seed)


class Embedder:
    """Wraps the dinov2 timm model + transform once; embeds arbitrary square-ish PIL crops."""
    def __init__(self, device=DEVICE):
        import timm
        from timm.data import resolve_data_config, create_transform
        self.model = timm.create_model(ENCODER_NAME, pretrained=True, num_classes=0, img_size=224).to(device).eval()
        cfg = resolve_data_config({}, model=self.model)
        cfg["input_size"] = (3, 224, 224)
        self.side = 224
        self.tf = create_transform(**cfg)
        self.device = device

    @torch.no_grad()
    def embed_pil_list(self, pil_imgs, bs=64):
        """pil_imgs: list of PIL RGB/L images, any size -> will be used as-is through self.tf
        (create_transform already resizes/crops/normalizes to model input)."""
        feats = []
        batch = []
        def flush():
            nonlocal batch
            if not batch: return
            x = torch.stack(batch).to(self.device)
            f = self.model(x).float().cpu().numpy()
            feats.append(f); batch = []
        for im in pil_imgs:
            if im.mode != "RGB":
                im = im.convert("RGB")
            batch.append(self.tf(im))
            if len(batch) >= bs: flush()
        flush()
        E = np.concatenate(feats) if feats else np.zeros((0, 384), dtype=np.float32)
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        return E


def ink_crop(img, margin=4):
    """L-mode PIL -> tight crop to ink bbox (pre-binarize with same <200 threshold as compare_datasets.patches)."""
    a = np.asarray(img)
    ys, xs = np.where(a < 200)
    if len(ys) < 10:
        return None
    x0, x1 = max(0, xs.min() - margin), min(img.width, xs.max() + 1 + margin)
    y0, y1 = max(0, ys.min() - margin), min(img.height, ys.max() + 1 + margin)
    return img.crop((x0, y0, x1, y1))


def pad_to_square_resize(img, target=224, bg=255):
    """Resize preserving aspect ratio so the longer side = target, pad the rest with white, center."""
    w, h = img.size
    scale = target / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    img_r = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("L", (target, target), bg)
    canvas.paste(img_r, ((target - nw) // 2, (target - nh) // 2))
    return canvas


def resize_h64_pad(img, target_h=64, canvas=224, bg=255):
    """Resize to fixed height 64px (protocol §5.1(b)5), then pad onto a canvas x canvas white bg, centered."""
    w, h = img.size
    nw = max(1, int(w * target_h / h))
    img_r = img.resize((nw, target_h), Image.LANCZOS)
    out = Image.new("L", (canvas, canvas), bg)
    x0 = max(0, (canvas - nw) // 2)
    y0 = (canvas - target_h) // 2
    # if word wider than canvas, center-crop the resized word to canvas width
    if nw > canvas:
        cx0 = (nw - canvas) // 2
        img_r = img_r.crop((cx0, 0, cx0 + canvas, target_h))
        x0 = 0
        nw = canvas
    out.paste(img_r, (x0, y0))
    return out


NORM_HEIGHT = 64  # matches the paper's own Hebrew line-height convention (Section 5.2.1); needed
                  # because matan real lines (~200-280px tall) and synthetic lines (~30-45px tall) are
                  # rendered at very different absolute scales - gap_thresh must be calibrated and
                  # applied in a common normalized scale, not raw pixels.

def segment_words(img, gap_thresh):
    """Resize to a fixed height (scale-normalize), binarize (Otsu), vertical projection, split at
    zero-ink runs > gap_thresh. Returns list of (x0,x1) column ranges of word segments, in the
    *resized/otsu* image's coordinate frame, plus that image itself (so caller can crop consistently)."""
    w, h = img.size
    nw = max(1, int(w * NORM_HEIGHT / h))
    img = img.resize((nw, NORM_HEIGHT), Image.LANCZOS)
    b = otsu_binarize(img)  # PIL, 0=ink,255=bg
    a = np.asarray(b)
    ink_cols = (a < 128).any(axis=0)  # column has any ink
    # find runs
    segs = []
    in_word = False
    gap = 0
    start = 0
    W = len(ink_cols)
    for x in range(W):
        if ink_cols[x]:
            if not in_word:
                start = x
                in_word = True
            gap = 0
        else:
            if in_word:
                gap += 1
                if gap > gap_thresh:
                    segs.append((start, x - gap + 1))
                    in_word = False
                    gap = 0
    if in_word:
        segs.append((start, W - gap if gap else W))
    # merge zero-width degenerate segs
    segs = [(s, e) for s, e in segs if e > s]
    return segs, b


def crop_word(binarized_img, x0, x1, margin=3):
    a = np.asarray(binarized_img)
    ys = np.where((a[:, max(0, x0 - margin):min(a.shape[1], x1 + margin)] < 128).any(axis=1))[0]
    if len(ys) == 0:
        y0, y1 = 0, a.shape[0]
    else:
        y0, y1 = max(0, ys.min() - margin), min(a.shape[0], ys.max() + 1 + margin)
    return binarized_img.crop((max(0, x0 - margin), y0, min(a.shape[1], x1 + margin), y1))


def calibrate_gap_thresh(real_lines, candidates=tuple(range(1, 41))):
    """Pick gap_thresh so median segment count over real target lines matches median label word count."""
    med_words = np.median([len(r["text"].split()) for r in real_lines])
    best = None
    for g in candidates:
        counts = []
        for r in real_lines:
            segs, _ = segment_words(r["image"], g)
            counts.append(len(segs))
        med_segs = np.median(counts)
        diff = abs(med_segs - med_words)
        if best is None or diff < best[0]:
            best = (diff, g, med_segs)
    return best[1], med_words, best[2]
