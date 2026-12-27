"""Scores the 4 new Bigram-5/6 corpora (DictaSeed + BY) at all four granularities, all 6
base metrics + KID. Merges into the same freefonts_granularity_results.json cache.

Usage:
    python metrics/score_bigram56.py
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import sys, os, json, gc
import numpy as np
import torch
from PIL import Image

from common import (Embedder, otsu_binarize, patches, segment_words, crop_word,
                     resize_h64_pad, calibrate_gap_thresh, ink_crop, pad_to_square_resize,
                     load_corpus_with_text, load_matan_pairs_with_text, load_matan_ref_images,
                     CACHE_DIR)
from compare_datasets import coverage_density, a_distance, vendi, mean_pairwise, kid
from block_processor import HebrewBlockProcessor

N = 2000
N_CALIB = 300
N_LINES_VIT = 100
TOKEN_CAP = 6000
NORM_HEIGHT = 64
RESULTS_JSON = os.path.join(CACHE_DIR, "freefonts_granularity_results.json")

CORPORA = {}   # set by the score_*.py entry points
# note: rebuilt 2026-09-03 from the properly-pruned review_connected-derived bank
# (bigrams_reviewed), taking Bigram-4 as base and redistributing into N equal shares


def resize_to_norm_height(img, target_h=NORM_HEIGHT):
    w, h = img.size
    if h == target_h:
        return img
    nw = max(1, int(w * target_h / h))
    return img.resize((nw, target_h), Image.LANCZOS)


def embed_patches_normalized(lines, embedder, bs=64):
    feats, batch = [], []
    def flush():
        nonlocal batch
        if not batch: return
        feats.append(embedder.embed_pil_list(batch, bs=len(batch)))
        batch.clear()
    for rec in lines:
        im = resize_to_norm_height(rec["image"])
        im = otsu_binarize(im)
        for p in patches(im, embedder.side):
            batch.append(p)
            if len(batch) >= bs: flush()
    flush()
    E = np.concatenate(feats) if feats else np.zeros((0, 384), dtype=np.float32)
    return E


def embed_words(lines, embedder, gap_thresh, bs=64):
    feats, batch = [], []
    retained = np.zeros(len(lines), dtype=bool)
    def flush():
        nonlocal batch
        if not batch: return
        feats.append(embedder.embed_pil_list(batch, bs=len(batch)))
        batch.clear()
    for li, rec in enumerate(lines):
        segs, botsu = segment_words(rec["image"], gap_thresh)
        lw = len(rec["text"].split())
        if len(segs) != lw:
            continue
        retained[li] = True
        for (x0, x1) in segs:
            crop = crop_word(botsu, x0, x1)
            if crop.width < 2 or crop.height < 2:
                retained[li] = False
                continue
            batch.append(resize_h64_pad(crop, target_h=64, canvas=224))
            if len(batch) >= bs: flush()
    flush()
    E = np.concatenate(feats) if feats else np.zeros((0, 384), dtype=np.float32)
    return E, retained


def embed_lines_resize(lines, embedder, bs=64):
    imgs = []
    for rec in lines:
        b = otsu_binarize(rec["image"])
        c = ink_crop(b)
        if c is None: continue
        imgs.append(pad_to_square_resize(c, target=224))
    return embedder.embed_pil_list(imgs, bs=bs) if imgs else np.zeros((0, 384), dtype=np.float32)


class Trocr384Embedder:
    MODEL_ID = "microsoft/trocr-base-handwritten"
    def __init__(self, device="cuda:0"):
        from transformers import VisionEncoderDecoderModel
        self.enc = VisionEncoderDecoderModel.from_pretrained(self.MODEL_ID).encoder.to(device).eval()
        self.proc = HebrewBlockProcessor(); self.proc.AUTOCROP = False
        self.device = device
    @torch.no_grad()
    def token_embeddings(self, pil_images, bs=16):
        feats = []
        for s in range(0, len(pil_images), bs):
            batch = pil_images[s:s + bs]
            pv = self.proc(batch)["pixel_values"].to(self.device)
            out = self.enc(pv).last_hidden_state
            tok = out[:, 1:, :]
            feats.append(tok.reshape(-1, tok.shape[-1]).float().cpu().numpy())
        E = np.concatenate(feats) if feats else np.zeros((0, 768), dtype=np.float32)
        return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def subsample(E, cap, seed=42):
    if len(E) <= cap: return E
    rng = np.random.default_rng(seed)
    return E[rng.choice(len(E), cap, replace=False)]


def score(name, X, R):
    cov, dens, prec = coverage_density(X, R)
    ad, acc = a_distance(X, R)
    km, ks = kid(X, R)
    return dict(name=name, Cover=cov, Dens=dens, Prec=prec,
                Vendi=vendi(X), PairD=mean_pairwise(X), A_dist=ad, clfAcc=acc,
                KID_mean=km, KID_std=ks, n=len(X))


def already_done(name, gran):
    with open(RESULTS_JSON) as f:
        cache = json.load(f)
    return any(r["name"] == name for r in cache["results"].get(gran, []))


def merge_into_cache(results):
    with open(RESULTS_JSON) as f:
        existing = json.load(f)
    for gran in ("patch", "word", "line", "vit_token"):
        existing["results"].setdefault(gran, [])
        for r in results.get(gran, []):
            existing["results"][gran] = [x for x in existing["results"][gran] if x["name"] != r["name"]]
            existing["results"][gran].append(r)
    with open(RESULTS_JSON, "w") as f:
        json.dump(existing, f, indent=2)


def main():
    embedder = Embedder()

    print("[calib] gap_thresh from real matan lines...", flush=True)
    real_lines = load_matan_pairs_with_text(N_CALIB)
    gap_thresh, med_words, med_segs = calibrate_gap_thresh(real_lines)

    print("[ref] matan reference (patch/word/line)...", flush=True)
    ref_imgs = load_matan_ref_images(N)
    ref_lines_img_only = [{"image": im} for im in ref_imgs]
    R_patch = embed_patches_normalized(ref_lines_img_only, embedder)
    R_line = embed_lines_resize(ref_lines_img_only, embedder)
    ref_word_lines = load_matan_pairs_with_text(N)
    R_word, ref_retained = embed_words(ref_word_lines, embedder, gap_thresh)
    print(f"  ref: patch {len(R_patch)} word {len(R_word)} line {len(R_line)}", flush=True)

    results = {"patch": [], "word": [], "line": []}

    def run_one(cid, lines):
        X_patch = embed_patches_normalized(lines, embedder)
        Xw, retained = embed_words(lines, embedder, gap_thresh)
        Xl = embed_lines_resize(lines, embedder)
        r_p = score(cid, X_patch, R_patch); r_p["granularity"] = "patch"
        r_w = score(cid, Xw, R_word); r_w["granularity"] = "word"; r_w["retention"] = float(retained.mean())
        r_l = score(cid, Xl, R_line); r_l["granularity"] = "line"
        results["patch"].append(r_p); results["word"].append(r_w); results["line"].append(r_l)
        print(f"  {cid}: patch Vendi={r_p['Vendi']:.3f} | word(ret={r_w['retention']:.2f}) Vendi={r_w['Vendi']:.3f} | "
              f"line Vendi={r_l['Vendi']:.3f}", flush=True)

    for cid, path in CORPORA.items():
        if already_done(cid, "patch"):
            print(f"[{cid}] already scored -- skipping", flush=True)
            continue
        print(f"[{cid}] loading + embedding (patch/word/line)...", flush=True)
        lines = load_corpus_with_text(path, N)
        run_one(cid, lines)
        del lines; gc.collect()
        merge_into_cache(results)
        results = {"patch": [], "word": [], "line": []}
        print(f"  [saved patch/word/line for {cid}]", flush=True)

    del embedder
    torch.cuda.empty_cache()
    print("\n[vit-token] loading microsoft/trocr-base-handwritten encoder...", flush=True)
    vit = Trocr384Embedder()
    ref_imgs_vit = load_matan_ref_images(N_LINES_VIT, seed=42)
    R_full = vit.token_embeddings(ref_imgs_vit)
    R_vit = subsample(R_full, TOKEN_CAP)
    print(f"  ref: {len(ref_imgs_vit)} lines -> {len(R_full)} tokens -> subsampled {len(R_vit)}", flush=True)

    results["vit_token"] = []

    def run_vit(cid, imgs):
        X_full = vit.token_embeddings(imgs)
        X_vit = subsample(X_full, TOKEN_CAP)
        r = score(cid, X_vit, R_vit)
        r["n_lines"] = N_LINES_VIT; r["n_tokens_full"] = len(X_full)
        results["vit_token"].append(r)
        print(f"  {cid}: n_tokens_full={len(X_full)} n_scored={r['n']} Vendi={r['Vendi']:.3f}", flush=True)

    for cid, path in CORPORA.items():
        if already_done(cid, "vit_token"):
            print(f"[vit-token][{cid}] already scored -- skipping", flush=True)
            continue
        print(f"[vit-token][{cid}] {N_LINES_VIT} lines -> ViT tokens ...", flush=True)
        lines = load_corpus_with_text(path, N_LINES_VIT, seed=42)
        run_vit(cid, [r["image"] for r in lines])
        del lines; gc.collect()
        merge_into_cache(results)
        results["vit_token"] = []
        print(f"  [saved vit-token for {cid}]", flush=True)

    print("\ndone. merged into ->", RESULTS_JSON)


if __name__ == "__main__":
    main()
