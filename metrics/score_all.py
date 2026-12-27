"""Unified re-scoring of every Hebrew corpus used in the paper, under ONE protocol.

Why: the metric values reported so far came from several script generations (N=2000 vs 5000,
the pre-2026-08-25 patch-resolution bug, the N_LINES_VIT=100 vit-token bug, and an anchor whose
word-level reference was its own training lines). This script recomputes all seven metrics at
all four granularities for all corpora with a single fixed protocol, reusing the scorer
project's own embedding and metric code unchanged.

Protocol
  * Reference R: the full HHD test split (1,455 lines, images only; same set CER is measured on)
    for ALL four granularities.
  * Word-gap threshold calibrated on 300 HHD *train* lines (needs transcripts; never test).
  * Candidate X: N_LINES = 5000 lines per corpus, drawn with seed 42 (the real-data anchor uses
    all 4,740 HHD train lines).
  * Per granularity, X is capped at M_CAP = 6000 vectors (seed 42) so that coverage/density/
    precision, which depend on |X|, are computed on the same budget for every corpus.
    vit-token draws 6000 tokens from all N_LINES lines (TOKEN_CAP, chunked).
  * Metrics (compare_datasets): coverage, density, precision (k=5), Vendi and mean pairwise
    distance (2000-vector subsample), proxy A-distance (balanced 5-fold logistic regression),
    KID (polynomial kernel, 10 x 1000 subsets, reported x1000).
  * Vendi uncertainty: SD over 10 independent 2000-vector subsamples.

Usage (ml_env python)
  python score_all.py --prep                    # embed + cache the HHD reference once
  python score_all.py --shard i --nshards n     # n parallel workers; resumable
  python score_all.py --merge                   # -> metrics_unified.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import sys, os, io, json, gc, glob, random, time
import numpy as np
import pandas as pd
from PIL import Image

from common import Embedder, load_corpus_with_text, calibrate_gap_thresh
from score_bigram56 import (embed_patches_normalized, embed_words, embed_lines_resize,
                            Trocr384Embedder, score)
from refix_vit_token_bigram_ladder import chunked_token_sample
from compare_datasets import vendi

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "metrics_unified.json")
N_LINES, M_CAP, SEED = 5000, 6000, 42
HHD = (DATA + "/hhd_parquet")
D = DATA
CORPORA = {}   # set by the score_*.py entry points


def load_parquet_lines(path, n=None, seed=SEED):
    df = pd.read_parquet(path, columns=["image", "text"])
    idx = list(range(len(df)))
    random.Random(seed).shuffle(idx)
    if n: idx = idx[:n]
    out = []
    for i in idx:
        cell = df["image"].iloc[i]
        b = cell["bytes"] if isinstance(cell, dict) else cell
        out.append({"image": Image.open(io.BytesIO(b)).convert("L"), "text": str(df["text"].iloc[i])})
    return out


def cap(E, m=M_CAP, seed=SEED):
    if len(E) <= m: return E
    return E[np.random.default_rng(seed).choice(len(E), m, replace=False)]


def vendi_sd(X, reps=10):
    return float(np.std([vendi(X, cap=2000, seed=s) for s in range(reps)]))


PER_DIR = os.path.join(HERE, "metrics")
REF_CACHE = os.path.join(HERE, "ref_cache.npz")


def per_file(cid):
    return os.path.join(PER_DIR, cid.replace("/", "__") + ".json")


def merge():
    """Collect the per-corpus result files into metrics_unified.json."""
    out = {"protocol": json.load(open(os.path.join(PER_DIR, "_protocol.json"))), "results": {}}
    for cid in CORPORA:
        if os.path.exists(per_file(cid)):
            out["results"][cid] = json.load(open(per_file(cid)))
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print(f"merged {len(out['results'])}/{len(CORPORA)} corpora -> {OUT_JSON}")


def main(shard=0, nshards=1, prep_only=False):
    os.makedirs(PER_DIR, exist_ok=True)
    if os.path.exists(OUT_JSON):           # migrate results of the earlier single-process run
        for cid, r in json.load(open(OUT_JSON))["results"].items():
            if not os.path.exists(per_file(cid)):
                json.dump(r, open(per_file(cid), "w"), indent=1)
    protocol = dict(N_LINES=N_LINES, M_CAP=M_CAP, SEED=SEED, reference="HHD test (all 1,455 lines)",
                    encoder_dino="vit_small_patch14_dinov2.lvd142m",
                    encoder_token="microsoft/trocr-base-handwritten (encoder), HebrewBlockProcessor AUTOCROP=False")
    emb, vit = Embedder(), Trocr384Embedder()

    if os.path.exists(REF_CACHE):
        z = np.load(REF_CACHE)
        R = {g: z[g] for g in ("patch", "word", "line", "vit_token")}
        gap, ref_ret_mean = int(z["gap"]), float(z["ret"])
    else:
        calib = load_parquet_lines(f"{HHD}/train-00000-of-00001.parquet", n=300, seed=7)
        gap, med_w, med_s = calibrate_gap_thresh(calib)
        ref = load_parquet_lines(f"{HHD}/test-00000-of-00001.parquet")
        R = {"patch": embed_patches_normalized(ref, emb)}
        R["word"], ref_ret = embed_words(ref, emb, gap)
        R["line"] = embed_lines_resize(ref, emb)
        R["vit_token"], _ = chunked_token_sample(vit, [r["image"] for r in ref], seed=SEED)
        ref_ret_mean = float(ref_ret.mean())
        np.savez(REF_CACHE, gap=gap, ret=ref_ret_mean, **R)
        del ref; gc.collect()
    protocol.update(gap_thresh=int(gap), reference_sizes={g: int(len(v)) for g, v in R.items()},
                    reference_word_retention=ref_ret_mean)
    json.dump(protocol, open(os.path.join(PER_DIR, "_protocol.json"), "w"), indent=1)
    print(f"[calib] gap_thresh={gap}  [ref] {protocol['reference_sizes']}", flush=True)
    if prep_only:
        return

    for i, (cid, path) in enumerate(CORPORA.items()):
        if i % nshards != shard or os.path.exists(per_file(cid)):
            continue
        if not os.path.exists(path):
            print(f"[{cid}] MISSING {path} -- skipped", flush=True); continue
        t0 = time.time()
        lines = (load_parquet_lines(path, N_LINES) if path.endswith(".parquet")
                 else load_corpus_with_text(path, N_LINES, seed=SEED))
        res = {"n_lines": len(lines)}
        X = {"patch": cap(embed_patches_normalized(lines, emb))}
        Xw, ret = embed_words(lines, emb, gap)
        X["word"] = cap(Xw); res["word_retention"] = float(ret.mean())
        X["line"] = cap(embed_lines_resize(lines, emb))
        X["vit_token"], _ = chunked_token_sample(vit, [r["image"] for r in lines], seed=SEED)
        for g in ("patch", "word", "line", "vit_token"):
            r = score(cid, X[g], R[g]); r.pop("name")
            r["Vendi_sd"] = vendi_sd(X[g])
            res[g] = r
        json.dump(res, open(per_file(cid), "w"), indent=1)
        print(f"[{cid}] {time.time()-t0:.0f}s  Vendi p/w/l/t = " +
              " ".join(f"{res[g]['Vendi']:.3f}" for g in ("patch", "word", "line", "vit_token")) +
              f"  PAD line {res['line']['A_dist']:.3f}  ret {res['word_retention']:.2f}", flush=True)
        del lines, X, Xw; gc.collect()
    print(f"shard {shard}/{nshards} DONE", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--prep", action="store_true", help="only embed + cache the HHD reference")
    ap.add_argument("--merge", action="store_true", help="collect per-corpus files into metrics_unified.json")
    a = ap.parse_args()
    merge() if a.merge else main(a.shard, a.nshards, a.prep)
