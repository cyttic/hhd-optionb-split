# -*- coding: utf-8 -*-
"""Option-B fine-tuned models (DictaGen 50k bigram model -> HHD Option-B train, seeds 42/43/44) re-decoded on the Option-B TEST set with
three character LMs that differ ONLY in their text:

  LM(BY+HHD)        exp38_char6_optbfull       Ben-Yehuda + Option-B train transcripts x18   (the paper's row; CONTROL: must reproduce it)
  LM(WikiGen+HHD)   exp38_char6_optbgenfull    WikiGen (sentences_llm3.txt) + transcripts x18
  LM(BY+WikiGen+HHD) exp38_char6_optbbygenfull  Ben-Yehuda + WikiGen + transcripts x18
All built by evaluation/build_exp38_lm.py (same recipe, leak guard = Option-B test texts). Decoding: CTC prefix beam search, beams 4 and 12,
alpha 1.3, beta 2.5 for all three (the fixed Option-B setting; the final models were trained on all train writers, dev included, so the
weights cannot be re-tuned on dev without retraining).

Model, tiling, beam search and scoring = the cells of notebooks/optionb_hhdft_human10bi_llmgen_50k_s42_colab.ipynb, exec'd
unchanged (charset 7, tiler/loader 9, model 11, charlm 19, beam search/scores 20). Local GPU = RTX 2080 (Turing) -> fp16; the published runs
used bf16, so the control can differ in the last decimal.

    python evaluation/eval_optionb_ft_lms.py
-> hhd_split2/optionb_ft_lms/results.json (+ predictions.json)
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import json, math, os, random, re, shutil, statistics as S, sys, tempfile  # noqa: F401

import jiwer, numpy as np, torch, torch.nn as nn, torch.nn.functional as F  # noqa: F401
from datasets import load_from_disk
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps  # noqa: F401
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, VisionEncoderDecoderModel  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OD = os.path.join(HERE, "optionb_ft_lms"); os.makedirs(OD, exist_ok=True)
OUT, PF = os.path.join(OD, "results.json"), os.path.join(OD, "predictions.json")
NB = json.load(open(os.path.join(REPO, "notebooks", "optionb_hhdft_human10bi_llmgen_50k_s42_colab.ipynb"), encoding="utf-8"))["cells"]
src = lambda i: "".join(NB[i]["source"])

device = "cuda"; AMP_DTYPE = torch.float16                      # local 2080 (Turing): fp16
ENC_SRC, ROW_H, SUB, BATCH, SEED = "microsoft/trocr-base-handwritten", 64, 2, 32, 42
CHARSET_REPO = "cyttic/exp35-trocr-large-en-ctc-seqhead-allreal-synpunct"
NUM_WORKERS, EVAL_BS, INIT_REPO = 8, 64, None
exec(src(7))                                                    # CHARS, C2I, N_CLASSES, encode, greedy
exec(src(9).split("# ---- HHD Option B")[0])                    # Tiler, tiler
exec("def collate" + src(9).split("def collate")[1].split("# how many training lines")[0])   # collate, loader
exec(src(11).split("def build_model")[0])                       # EncoderLinearCTC

LM_DIR = tempfile.mkdtemp(prefix="charlm_"); open(os.path.join(LM_DIR, "charlm.py"), "w", encoding="utf-8").write(src(19).split("\n", 1)[1])
_cwd = os.getcwd(); os.chdir(LM_DIR); exec(src(20).split("if RUN_FINAL:")[0]); os.chdir(_cwd)   # charlm, GG, beam_search, scores_full, test_logprobs

test = load_from_disk((DATA + "/hhd_optionb_split"))["test"]   # = cyttic/hhd-optionb-split, test
assert len(test) == 955, len(test)

LMDIR = os.path.join(HERE, "lm")
LMS = {"LM(BY+HHD)": "exp38_char6_optbfull.npz", "LM(WikiGen+HHD)": "exp38_char6_optbgenfull.npz",
       "LM(BY+WikiGen+HHD)": "exp38_char6_optbbygenfull.npz"}
ALPHA, BETA, BEAMS, SEEDS = 1.3, 2.5, (4, 12), (42, 43, 44)
REPO = "cyttic/optionb-hhdft-human10bi-llmgen-50k-s{}"
key = lambda lm, bw: f"beam {bw} + {lm} (alpha {ALPHA}, beta {BETA})"


def build():
    cfg = AutoConfig.from_pretrained(ENC_SRC).encoder               # architecture only; every weight comes from the fine-tuned checkpoint
    return EncoderLinearCTC(AutoModel.from_config(cfg), N_CLASSES).to(device)


def weights(repo):
    tmp = tempfile.mkdtemp(prefix="w_")
    try: return load_file(hf_hub_download(repo, "model.safetensors", cache_dir=tmp))
    finally: shutil.rmtree(tmp, ignore_errors=True)


res = json.load(open(OUT)) if os.path.exists(OUT) else {}; preds = json.load(open(PF)) if os.path.exists(PF) else {}
logits = {}
for s in SEEDS:
    repo = REPO.format(s); res.setdefault(repo, {}); preds.setdefault(repo, {})
    model = build(); model.load_state_dict(weights(repo), strict=True)
    L, R = test_logprobs(model, test); logits[repo] = (L, R)
    Hg = [greedy(lp, n) for lp, n in L]; res[repo]["greedy (no LM)"] = scores_full(R, Hg); preds[repo]["greedy (no LM)"] = Hg
    print(f"s{s}: greedy CER {100*res[repo]['greedy (no LM)']['cer']:.2f} WER {100*res[repo]['greedy (no LM)']['wer']:.2f}", flush=True)
    del model; torch.cuda.empty_cache()

for lm_name, f in LMS.items():
    GG["lm"] = charlm.CharKN.load(os.path.join(LMDIR, f))
    for bw in BEAMS:
        GG["beam"] = bw
        for s in SEEDS:
            repo = REPO.format(s); k = key(lm_name, bw)
            if k in res[repo]: continue
            L, R = logits[repo]
            with mp.get_context("fork").Pool(os.cpu_count()) as pool:
                H = pool.map(beam_search, [(lp, n, ALPHA, BETA) for lp, n in L], chunksize=8)
            res[repo][k] = scores_full(R, H); preds[repo][k] = H
            print(f"s{s}: {k:50s} CER {100*res[repo][k]['cer']:.2f} WER {100*res[repo][k]['wer']:.2f}", flush=True)
            json.dump(res, open(OUT, "w"), indent=1); json.dump(preds, open(PF, "w"), ensure_ascii=False)

fmt = lambda v: f"{S.mean(v):6.2f} ± {S.stdev(v):.2f}"
print("\n== Option-B test, fine-tuned model, mean ± sd over 3 seeds (%)")
for k in res[REPO.format(42)]:
    c = [100 * res[REPO.format(s)][k]["cer"] for s in SEEDS]; w = [100 * res[REPO.format(s)][k]["wer"] for s in SEEDS]
    print(f"  {k:52s} CER {fmt(c)} | WER {fmt(w)}")
