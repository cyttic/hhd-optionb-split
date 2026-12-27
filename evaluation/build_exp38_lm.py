# -*- coding: utf-8 -*-
"""exp38: character 6-gram LM + word counts built ONLY from the text TrOCR_Hebrew also saw:
  * Ben-Yehuda literary Hebrew (sentences_byp_punct.txt -- the text exp2's synthetic pretraining was rendered from)
  * the HHD TRAIN transcripts, repeated HHD_REPEAT times (= 18, the number of epochs TrOCR_Hebrew fine-tuned for, so both models
    are exposed to the HHD text equally often)
No LLM-generated text, no SCE, no Pinkas, no benchmark text, NO HHD test transcripts.

Three variants (same recipe):
  tune : BY + HHD train MINUS the 109 dev writers' transcripts   -> used for tuning decoder settings on the dev writers (dev text unseen)
  full : BY + the FULL HHD train transcripts                       -> used for the final test decoding
  by   : Ben-Yehuda ONLY (no HHD transcripts) -- the strict "no HHD text" reference
  bygen: Ben-Yehuda + DictaGen (sentences_llm3.txt, the full LLM-generated corpus), no HHD transcripts -- LM1 of exp39 (2026-10-12:
         one LM, identical for all datasets and experiments)
  gen  : DictaGen ONLY (sentences_llm3.txt), no HHD transcripts -- the DictaGen counterpart of `by`
  genfull  : DictaGen (WikiGen) + the FULL HHD train transcripts
  bygenfull: Ben-Yehuda + DictaGen + the FULL HHD train transcripts
             Both Option-B only (optbgenfull / optbbygenfull), HHD transcripts x18 as in `full`.
Leakage guard: every BY line equal (after normalisation) to an HHD test transcript (and, for `tune`, to a dev transcript) is dropped.

    python evaluation/build_exp38_lm.py tune
    python evaluation/build_exp38_lm.py full
-> evaluation/lm/exp38_char6_<variant>.npz and evaluation/lm/exp38_words_<variant>.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import collections
import json
import os
import random
import re
import sys
import time

from datasets import concatenate_datasets, load_dataset
from huggingface_hub import hf_hub_download

import charlm  # noqa: E402

variant = sys.argv[1]
OPTB = variant.startswith("optb")   # optbfull / optbhhdfull: the Option-B split (cyttic/hhd-optionb-split), same recipes as full / hhdfull
if OPTB: variant = variant[4:]
assert variant in ("tune", "full", "by", "bygen", "gen", "hhdtune", "hhdfull", "genfull", "bygenfull")   # hhdtune/hhdfull = HHD train transcripts ONLY (no Ben-Yehuda), for the HHD-only protocol      # by = Ben-Yehuda ONLY (no HHD transcripts at all)
HHD_REPEAT = 1 if variant.startswith("hhd") else 18
ROOT = FILES
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(os.path.join(HERE, "lm"), exist_ok=True)
NAME = ("optb" if OPTB else "") + variant
OUT = os.path.join(HERE, "lm", f"exp38_char6_{NAME}.npz")

chars = json.load(open(hf_hub_download("cyttic/exp35-trocr-large-en-ctc-seqhead-allreal-synpunct", "charset.json")))["chars"]
ok_chars = set("".join(chars[1:]))
alphabet = "".join(chars[1:])

# ---- HHD split (identical to exp36/37/38) ----
if OPTB:   # Option B: paragraph- and writer-disjoint; LM text = the whole new train set, guard = the new test texts
    assert variant in ("full", "hhdfull", "genfull", "bygenfull"), variant
    from datasets import load_from_disk; ob = load_from_disk((DATA + "/hhd_optionb_split"))   # = cyttic/hhd-optionb-split
    test_texts = {charlm.normalize(t) for t in ob["test"]["text"]}
    hhd_lines = [charlm.normalize(t) for t in ob["train"]["text"]]
else:
    hhd = load_dataset("cyttic/trocr-hebrew-matan")
    orig_test_w = set("hhd:" + w for w in hhd["test"]["writer"])
    hw = ["hhd:" + w for w in concatenate_datasets([hhd["train"], hhd["test"]])["writer"]]
    wr = sorted(set(hw)); random.Random(42).shuffle(wr)
    n = int(len(wr) * 0.2); assert set(wr[:n]) == orig_test_w; dev_w = set(wr[n:2 * n])
    tw = ["hhd:" + w for w in hhd["train"]["writer"]]; ttexts = hhd["train"]["text"]
    dev_texts = {charlm.normalize(t) for t, w in zip(ttexts, tw) if w in dev_w}
    test_texts = {charlm.normalize(t) for t in hhd["test"]["text"]}
    hhd_lines = [charlm.normalize(t) for t, w in zip(ttexts, tw) if variant in ("full", "hhdfull") or (variant in ("tune", "hhdtune") and w not in dev_w)]   # "by": none
hhd_lines = [t for t in hhd_lines if t and set(t) <= ok_chars]
held = test_texts | (dev_texts if not OPTB and variant in ("tune", "by", "bygen", "gen") else set())
print(f"variant {variant}: HHD train transcripts used {len(hhd_lines)} (x{HHD_REPEAT}) | guarded texts {len(held)}", flush=True)

lines, stats = [], {"read": 0, "leak": 0, "oov": 0, "empty": 0}
SOURCES = ([] if variant.startswith("hhd") else ["sentences_llm3.txt"] if variant in ("gen", "genfull") else
           ["sentences_byp_punct.txt"] + (["sentences_llm3.txt"] if variant in ("bygen", "bygenfull") else []))
for raw in (r for f in SOURCES for r in open(os.path.join(ROOT, f), encoding="utf-8")):
    stats["read"] += 1
    t = charlm.normalize(raw)
    if not t: stats["empty"] += 1
    elif t in held: stats["leak"] += 1
    elif not set(t) <= ok_chars: stats["oov"] += 1
    else: lines.append(t)
print(f"{' + '.join(SOURCES)}: {stats} -> {len(lines):,} lines", flush=True)
corpus = lines + hhd_lines * HHD_REPEAT
print(f"corpus {len(corpus):,} lines, {sum(map(len, corpus)):,} chars", flush=True)

words = collections.Counter()
for t in corpus: words.update(re.findall(r"[א-ת]+", t))
json.dump(words, open(os.path.join(HERE, "lm", f"exp38_words_{NAME}.json"), "w"), ensure_ascii=False)
print(f"word vocabulary {len(words):,}", flush=True)

t0 = time.time()
lm = charlm.train(corpus, alphabet, order=6, prune_min=(1, 1, 1, 2, 2, 2), log=lambda m: print(m, flush=True))
lm.save(OUT)
json.dump({"variant": NAME, "sources": SOURCES, "text_lines": len(lines), "hhd_train_lines": len(hhd_lines), "hhd_repeat": HHD_REPEAT, "stats": stats,
           "order": 6}, open(OUT.replace(".npz", ".json"), "w"), indent=1)
print(f"trained in {time.time()-t0:.0f}s -> {OUT} ({os.path.getsize(OUT)/1e6:.1f} MB)", flush=True)
