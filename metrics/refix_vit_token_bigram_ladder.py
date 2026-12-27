"""Re-score the vit-token granularity ONLY for all 12 Bigram-1..6 ladder corpora (both
DictaSeed and BY text tracks), fixing the N_LINES_VIT=100 undersampling bug (see
vit-token-sample-size-bug memory note / common.py docstring): the vit-token line-count now
matches N=2000, same as patch/word/line, instead of 100. patch/word/line are untouched --
they were already at N=2000 and don't need re-scoring.

The matan reference set for vit-token is ALSO re-embedded at 2000 lines (it had the same bug).

Usage:
    python metrics/refix_vit_token_bigram_ladder.py
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import sys, os, json, gc
import numpy as np
import torch

from common import load_corpus_with_text, load_matan_ref_images, CACHE_DIR
from compare_datasets import a_distance, vendi, mean_pairwise, kid, coverage_density
from score_bigram56 import Trocr384Embedder, subsample, score

N = 2000
N_LINES_VIT = 2000   # FIXED: was 100
TOKEN_CAP = 6000
CHUNK_LINES = 100   # process lines in small chunks and subsample each chunk immediately,
                     # so peak memory never holds all ~N_LINES_VIT*576 tokens at once


def chunked_token_sample(vit, imgs, quota=TOKEN_CAP, chunk_lines=CHUNK_LINES, seed=42):
    """Embed `imgs` in small line-chunks, immediately subsampling each chunk down to its
    share of `quota` tokens before moving on -- bounds peak memory to one chunk's tokens
    instead of all len(imgs)*~576 tokens at once. Returns (X_sample, n_tokens_full)."""
    rng = np.random.default_rng(seed)
    n_chunks = -(-len(imgs) // chunk_lines)
    per_chunk = -(-quota // n_chunks)
    pieces = []
    n_tokens_full = 0
    for c in range(n_chunks):
        batch_imgs = imgs[c * chunk_lines:(c + 1) * chunk_lines]
        emb = vit.token_embeddings(batch_imgs, bs=16)
        n_tokens_full += len(emb)
        take = min(per_chunk, len(emb))
        idx = rng.choice(len(emb), take, replace=False)
        pieces.append(emb[idx].copy())
        del emb
    X = np.concatenate(pieces) if pieces else np.zeros((0, 768), dtype=np.float32)
    if len(X) > quota:
        idx = rng.choice(len(X), quota, replace=False)
        X = X[idx]
    return X, n_tokens_full


RESULTS_JSON = os.path.join(CACHE_DIR, "freefonts_granularity_results.json")
OUT_JSON = os.path.join(CACHE_DIR, "vittoken_refix.json")

CORPORA = {}   # set by the score_*.py entry points


def already_done(name):
    with open(RESULTS_JSON) as f:
        cache = json.load(f)
    for r in cache["results"].get("vit_token", []):
        if r["name"] == name and r.get("n_lines") == N_LINES_VIT:
            return True
    return False


def merge_into_cache(new_rows):
    with open(RESULTS_JSON) as f:
        existing = json.load(f)
    existing["results"].setdefault("vit_token", [])
    for r in new_rows:
        existing["results"]["vit_token"] = [x for x in existing["results"]["vit_token"] if x["name"] != r["name"]]
        existing["results"]["vit_token"].append(r)
    with open(RESULTS_JSON, "w") as f:
        json.dump(existing, f, indent=2)


def main():
    print("[vit-token] loading microsoft/trocr-base-handwritten encoder...", flush=True)
    vit = Trocr384Embedder()
    print(f"[ref] matan reference -- {N_LINES_VIT} lines (was 100) ...", flush=True)
    ref_imgs_vit = load_matan_ref_images(N_LINES_VIT, seed=42)
    n_ref_lines = len(ref_imgs_vit)
    R_vit, n_ref_tokens = chunked_token_sample(vit, ref_imgs_vit, seed=42)
    print(f"  ref: {n_ref_lines} lines -> {n_ref_tokens} tokens -> subsampled {len(R_vit)}", flush=True)
    del ref_imgs_vit
    gc.collect()

    all_new = []
    for cid, path in CORPORA.items():
        if already_done(cid):
            print(f"[{cid}] already re-scored at N_LINES_VIT={N_LINES_VIT} -- skipping", flush=True)
            continue
        print(f"[vit-token][{cid}] {N_LINES_VIT} lines -> ViT tokens ...", flush=True)
        lines = load_corpus_with_text(path, N_LINES_VIT, seed=42)
        imgs = [r["image"] for r in lines]
        X_vit, n_tokens_full = chunked_token_sample(vit, imgs, seed=42)
        r = score(cid, X_vit, R_vit)
        r["n_lines"] = N_LINES_VIT; r["n_tokens_full"] = n_tokens_full
        print(f"  {cid}: n_tokens_full={n_tokens_full} n_scored={r['n']} Vendi={r['Vendi']:.3f}", flush=True)
        all_new.append(r)
        merge_into_cache([r])
        del lines, imgs, X_vit
        gc.collect()

    with open(OUT_JSON, "w") as f:
        json.dump(all_new, f, indent=2, default=str)
    print("\nsaved ->", OUT_JSON)
    print("merged into ->", RESULTS_JSON)


if __name__ == "__main__":
    main()
