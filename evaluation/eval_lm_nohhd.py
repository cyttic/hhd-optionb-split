# -*- coding: utf-8 -*-
"""exp39: re-decode the 6 HHD-geometry-fitted models (WebFonts mix / human unigram WITHOUT jitter / human bigram x BYP / LLMGen, 250k)
on HHD TEST with character 6-gram KN LMs that contain NO HHD text (the HHD-train LM leaks -- it has seen
433 of the 1,455 HHD test lines verbatim):
  lm1_bygen = Ben-Yehuda + DictaGen  (LM1: one LM, identical for all datasets)   evaluation/lm/exp38_char6_bygen.npz
  lm_byp    = Ben-Yehuda only                                                     evaluation/lm/exp38_char6_by.npz
  lm_gen    = DictaGen only (sentences_llm3.txt)                                  evaluation/lm/exp38_char6_gen.npz
(evaluation/build_exp38_lm.py <variant>; every line equal to an HHD test or dev transcript removed.)

Protocol (no tuning on test):
  1. log-probs of every model on HHD DEV (1,091 lines, the 109 dev writers) and HHD TEST, cached (shared cache lm_byp/logprobs);
  2. check: greedy and beam 4 + HHD LM (alpha 2.0, beta 6.0) must reproduce the notebooks' results.json;
  3. per LM: grid (alpha, beta) on DEV with beam 4, pooled over the 6 models (mean CER) -> one setting per LM;
  4. TEST, beam 4: each LM at its dev-chosen setting.

    python evaluation/eval_lm_nohhd.py
-> evaluation/lm_nohhd/results.json, evaluation/lm_nohhd/results.csv
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import itertools, json, math, multiprocessing as mp, os, random, re, sys, unicodedata

import jiwer
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import concatenate_datasets, load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from safetensors.torch import load_file
from transformers import VisionEncoderDecoderModel

import charlm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "lm_nohhd"); os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(HERE, "lm_byp", "logprobs"); os.makedirs(CACHE, exist_ok=True)
LMDIR = LM_DIR
ROW_H, SUB, ENC, NEG = 64, 2, "microsoft/trocr-base-handwritten", -1e30
MODELS = [f"cyttic/exp39-ctc-{s}-hhdgeom-{c}" for s in ("webfonts10mix", "human10uninoaug", "human10bi") for c in ("byp", "llmgen")]
BEAM = 4
# the no-HHD LMs (exp38/build_exp38_lm.py <variant>; every line equal to an HHD test or dev transcript removed)
NOHHD = {"lm1_bygen": "bygen", "lm_byp": "by", "lm_gen": "gen"}   # BYP + DictaGen / BYP only / DictaGen only
GRID_A, GRID_B = (0.5, 1.0, 1.5, 2.0, 2.5), (0.0, 2.0, 4.0, 6.0)
cuda = "cuda" if torch.cuda.is_available() else "cpu"


class Tiler:                                                    # identical to the exp38 / exp39 notebooks
    C, P = 384, 16
    def __init__(self, row_h):
        self.H = row_h; self.R = self.C // row_h; self.max_cols = self.R * (self.C // self.P)
    def __call__(self, image):
        image = ImageOps.mirror(image.convert("RGB")); w, h = image.size
        nw = max(1, round(w * self.H / h)); image = image.resize((nw, self.H), Image.LANCZOS)
        cont = Image.new("RGB", (self.C, self.C), (255, 255, 255)); arr = np.array(image)
        sx, r = 0, 0
        while sx < nw and r < self.R:
            seg = arr[:, sx:sx + self.C]; cont.paste(Image.fromarray(seg), (0, r * self.H)); sx += seg.shape[1]; r += 1
        used = min(nw, self.R * self.C)
        t = torch.tensor(np.array(cont), dtype=torch.float32).permute(2, 0, 1) / 255.0
        return (t - 0.5) / 0.5, min(self.max_cols, math.ceil(used / self.P))
tiler = Tiler(ROW_H)


class EncoderLinearCTC(nn.Module):
    def __init__(self, vit, n_classes):
        super().__init__()
        self.vit = vit
        if getattr(self.vit, "pooler", None) is not None: self.vit.pooler = None
        self.Hd = vit.config.hidden_size; self.n_special = 1; self.k = ROW_H // 16; self.n_classes = n_classes
        self.classifier = nn.Linear(self.k * self.Hd, SUB * n_classes)
    def forward(self, px):
        tok = self.vit(pixel_values=px).last_hidden_state[:, self.n_special:]
        B, R = tok.shape[0], tiler.R
        g = tok.reshape(B, 24, 24, self.Hd)[:, :R * self.k]
        g = g.reshape(B, R, self.k, 24, self.Hd).permute(0, 1, 3, 2, 4).reshape(B, R * 24, self.k * self.Hd)
        return F.log_softmax(self.classifier(g).reshape(B, R * 24 * SUB, self.n_classes).float(), dim=-1)


def splits():
    hhd = load_dataset("cyttic/trocr-hebrew-matan")
    orig_test_w = set("hhd:" + w for w in hhd["test"]["writer"])
    hw = ["hhd:" + w for w in concatenate_datasets([hhd["train"], hhd["test"]])["writer"]]
    wr = sorted(set(hw)); random.Random(42).shuffle(wr)
    n = int(len(wr) * 0.2); assert set(wr[:n]) == orig_test_w; dev_w = set(wr[n:2 * n])
    tw = ["hhd:" + w for w in hhd["train"]["writer"]]
    return {"dev": hhd["train"].select([i for i, w in enumerate(tw) if w in dev_w]), "test": hhd["test"]}


@torch.no_grad()
def logprobs(repo, split, name):
    path = os.path.join(CACHE, f"{repo.split('/')[1]}_{name}.npz")
    chars = json.load(open(hf_hub_download(repo, "charset.json")))["chars"]
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)                       # keep only the real frames of each line (the rest is padding)
        return [(np.asarray(lp[:n], np.float16), n) for lp, n in zip(z["lp"], z["n"].tolist())], chars
    model = EncoderLinearCTC(VisionEncoderDecoderModel.from_pretrained(ENC).encoder, len(chars))
    model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")), strict=True); model.to(cuda).eval(); out = []
    for s in range(0, len(split), 32):
        rows = split[s:s + 32]; pre = [tiler(im) for im in rows["image"]]
        px = torch.stack([p for p, _ in pre]).to(cuda); cols = torch.tensor([c for _, c in pre])
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda == "cuda"):
            lp = model(px)
        lp = lp.float().cpu().numpy(); out += [(lp[i][:int(cols[i]) * SUB].astype(np.float16), int(cols[i]) * SUB) for i in range(len(pre))]
    del model; torch.cuda.empty_cache()
    np.savez(path, lp=np.array([o[0] for o in out], dtype=object), n=np.array([o[1] for o in out]))
    return out, chars


def _lse(a, b):
    if a < b: a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


G = {}


def beam_search(args):                                          # the notebooks' CTC prefix beam search with a character LM (word term off)
    logprobs_, length, alpha, beta = args
    chars, lm = G["chars"], G["lm"]; beam, top_k, min_logp, blank = BEAM, 8, -12.0, 0
    lp = np.asarray(logprobs_[:length], np.float64); lm_cache = {}
    def fuse(prefix, c):
        key = (prefix[-12:], c); v = lm_cache.get(key)
        if v is None:
            v = alpha * lm.logprob(prefix, c) + beta; lm_cache[key] = v
        return v
    beams = {"": (0.0, NEG)}
    for t in range(lp.shape[0]):
        row = lp[t]; cand = np.argpartition(row, -top_k)[-top_k:]; cand = [int(k) for k in cand if row[k] > min_logp]; nxt = {}
        for prefix, (pb, pnb) in beams.items():
            ptot = _lse(pb, pnb)
            for k in cand:
                p = row[k]
                if k == blank:
                    b, nb = nxt.get(prefix, (NEG, NEG)); nxt[prefix] = (_lse(b, ptot + p), nb); continue
                c = chars[k]
                if prefix and c == prefix[-1]:
                    b, nb = nxt.get(prefix, (NEG, NEG)); nxt[prefix] = (b, _lse(nb, pnb + p)); src = pb
                else:
                    src = ptot
                if src <= NEG: continue
                ext = prefix + c; b, nb = nxt.get(ext, (NEG, NEG)); nxt[ext] = (b, _lse(nb, src + p + fuse(prefix, c)))
        beams = dict(sorted(nxt.items(), key=lambda kv: _lse(*kv[1]), reverse=True)[:beam]) or {"": (0.0, NEG)}
    return max(beams.items(), key=lambda kv: _lse(*kv[1]))[0]


def greedy(lp, n_, chars):
    out, prev = [], 0
    for k in np.asarray(lp[:n_], np.float32).argmax(-1).tolist():
        if k != prev and k != 0: out.append(chars[k])
        prev = k
    return "".join(out)


def decode(L, chars, lm, alpha, beta):
    G.update(chars=chars, lm=lm)
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        return pool.map(beam_search, [(lp, n_, alpha, beta) for lp, n_ in L], chunksize=8)


def scores(R, H):                                               # = the notebooks' scores_full
    nop = lambda t: re.sub(r" +", " ", "".join(c for c in t if not unicodedata.category(c).startswith("P"))).strip()
    def cer_of(f):
        k = [i for i in range(len(R)) if f(R[i]).strip()]
        return jiwer.cer([f(R[i]) for i in k], [f(H[i]) for i in k])
    k = [i for i, r in enumerate(R) if r.strip()]
    return {"cer": jiwer.cer([R[i] for i in k], [H[i] for i in k]), "wer": jiwer.wer([R[i] for i in k], [H[i] for i in k]), "cer_nopunct": cer_of(nop)}


if __name__ == "__main__":
    S = splits(); R = {k: list(v["text"]) for k, v in S.items()}
    LM = {k: charlm.CharKN.load(os.path.join(LMDIR, f"exp38_char6_{v}.npz")) for k, v in {"hhd": "hhdfull", **NOHHD}.items()}
    LP = {}
    for m in MODELS:
        for k in ("dev", "test"):
            LP[(m, k)] = logprobs(m, S[k], k)
        print("log-probs", m, flush=True)
    res = {"models": MODELS, "beam": BEAM, "lm_hhd": "exp38_char6_hhdfull (HHD train transcripts only)",
           "lms": {k: f"exp38_char6_{v}" for k, v in NOHHD.items()}, "test": {}, "dev_grid": {}, "dev_choice": {}}
    # 2. reproduce the notebooks (greedy, beam 4 + HHD LM 2.0/6.0) on TEST
    for m in MODELS:
        L, chars = LP[(m, "test")]
        res["test"][m] = {"greedy": scores(R["test"], [greedy(lp, n, chars) for lp, n in L]),
                          "hhd_lm_2.0_6.0": scores(R["test"], decode(L, chars, LM["hhd"], 2.0, 6.0))}
        print(f"{m}: greedy {res['test'][m]['greedy']['cer']:.4f} | HHD LM {res['test'][m]['hhd_lm_2.0_6.0']['cer']:.4f}", flush=True)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    # 3./4. each no-HHD LM: (alpha, beta) on DEV pooled over the 6 models, then TEST once at the dev choice
    cols = ["greedy", "hhd_lm_2.0_6.0"]
    for name in NOHHD:
        grid = res["dev_grid"].setdefault(name, {})
        for a, b in itertools.product(GRID_A, GRID_B):
            c = [scores(R["dev"], decode(LP[(m, "dev")][0], LP[(m, "dev")][1], LM[name], a, b))["cer"] for m in MODELS]
            grid[f"{a}_{b}"] = {"per_model": dict(zip(MODELS, c)), "mean": float(np.mean(c))}
            print(f"dev {name} alpha {a} beta {b}: mean CER {np.mean(c):.4f}", flush=True)
            json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
        best = min(grid, key=lambda k: grid[k]["mean"]); ba, bb = map(float, best.split("_"))
        res["dev_choice"][name] = {"alpha": ba, "beta": bb}
        print(f"dev choice for {name}: alpha {ba} beta {bb}", flush=True)
        for m in MODELS:
            L, chars = LP[(m, "test")]
            res["test"][m][f"{name}_{ba}_{bb}"] = scores(R["test"], decode(L, chars, LM[name], ba, bb))
            print(f"TEST {name} {m}: CER {res['test'][m][f'{name}_{ba}_{bb}']['cer']:.4f}", flush=True)
        cols.append(f"{name}_{ba}_{bb}")
        json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    with open(os.path.join(OUT, "results.csv"), "w") as f:
        f.write("model," + ",".join(f"{c}_cer,{c}_cer_nopunct,{c}_wer" for c in cols) + "\n")
        for m in MODELS:
            f.write(m.split("/")[1] + "," + ",".join(f"{res['test'][m][c]['cer']*100:.2f},{res['test'][m][c]['cer_nopunct']*100:.2f},{res['test'][m][c]['wer']*100:.2f}" for c in cols) + "\n")
    print(open(os.path.join(OUT, "results.csv")).read())
