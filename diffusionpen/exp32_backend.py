# -*- coding: utf-8 -*-
"""exp32 backend: exp7's ViT encoder + a CTC head (TrOCR_Hebrew/exp32), weights on the public
HF repo cyttic/exp32-exp7-encoder-ctc-<arm> (safetensors -- no pickle).

Pipeline, identical to training:
  exp7's HebrewBlockProcessor (AUTOCROP=False: mirror -> 64 px -> tile into 384x384)
  -> ViT (exp7 architecture, fine-tuned) -> 24x24 patch grid regrouped into reading order
  (one frame per 16 px column, split into 2 sub-frames) -> CTC over the model's 198 classes
  -> OUR decoding: CTC prefix beam search (ctc_decode.py, beam 12) fused with OUR character
  6-gram Kneser-Ney LM (charlm.py, lm/heb_char6_kn.npz, trained on our Ben-Yehuda + LLMGen
  corpora). The UI's beams value is ignored.

No Mishkefet code or data is used here (the character set comes from each model's charset.json).
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import json
import math
import os
import re
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image, ImageOps

import charlm
import ctc_decode

MODELS = {"exp32-ctc-realsyn": "cyttic/exp32-exp7-encoder-ctc-realsyn",
          "exp32-ctc-real": "cyttic/exp32-exp7-encoder-ctc-real",
          "exp32-ctc-seqhead": "cyttic/exp32-exp7-encoder-ctc-seqhead",   # 2-layer transformer head
          "exp33-ctc-allreal": "cyttic/exp33-exp7-encoder-ctc-seqhead-allreal",   # seqhead, all real Hebrew
          "exp34-ctc-synpunct-iam": "cyttic/exp34-exp7-encoder-ctc-seqhead-allreal-synpunct-iam",  # + synth digits/punct + IAM
          "exp34-ctc-synpunct": "cyttic/exp34-exp7-encoder-ctc-seqhead-allreal-synpunct",          # + synth digits/punct
          "exp34-ctc-synpunct-punctdec": "cyttic/exp34-exp7-encoder-ctc-seqhead-allreal-synpunct",  # same weights, punctuation-aware decoder
          "exp35-ctc-base-en": "cyttic/exp35-trocr-base-en-ctc-seqhead-allreal-synpunct",     # TrOCR-base encoder, no Hebrew pretraining
          "exp35-ctc-large-en": "cyttic/exp35-trocr-large-en-ctc-seqhead-allreal-synpunct",   # TrOCR-large encoder (ViT-L, 24 layers)
          "exp35-ctc-large-en-punctdec": "cyttic/exp35-trocr-large-en-ctc-seqhead-allreal-synpunct",
          "exp35-ctc-large-en-punctdec-dictabert": "cyttic/exp35-trocr-large-en-ctc-seqhead-allreal-synpunct"}  # + beam 64 + DictaBERT rescoring
# Decoding (TrOCR_Hebrew/exp35/compare_lm_decoder.py, chosen on HHD validation, exp35 large):
#   plain: LM scores every character            alpha 0.5, beta 1.0  -> val CER 3.33
#   punct-aware (the *-punctdec names): LM scores Hebrew letters + space only, other characters
#          get the length bonus and are dropped from the LM context  alpha 0.3, beta 0.6 -> 3.29
# (Mishkefet's LM + decoder gave 3.96 plain / 3.27 punct-aware.) Our LM was trained on punctuated
# text, so plain decoding no longer deletes punctuation -- plain is the default.
PUNCT_DECODER = {"exp34-ctc-synpunct-punctdec", "exp35-ctc-large-en-punctdec", "exp35-ctc-large-en-punctdec-dictabert"}
# Second pass (TrOCR_Hebrew/exp35/dictabert_rescore.py, `evaln 64`, chosen on HHD validation): the punct-aware beam keeps 64
# hypotheses; each gets  fused beam score + lam * PLL + mu * n,  PLL = DictaBERT pseudo-log-likelihood (every word piece masked
# in turn), n = number of word pieces.  lam 0.25, mu 1.75 -> HHD val 2.80 (vs 2.86); ivrit.ai benchmark micro 0.1332 / median line 0.0952.
# With TTA the 64-best lists of the 3 scales are POOLED before rescoring (TrOCR_Hebrew/exp35/rescore_pool.py): HHD val 2.59 (vs 2.80
# when the most confident scale's list alone was rescored); benchmark micro 0.1225 / median line 0.0794 (vs 0.1298 / 0.0952).
RESCORE = {"exp35-ctc-large-en-punctdec-dictabert": dict(beam=64, lam=0.25, mu=1.75)}
_MLM = None
LM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lm", "heb_char6_kn.npz")
DECODE = {"plain": dict(alpha=0.5, beta=1.0), "punct": dict(alpha=0.3, beta=0.6, lm_only="[א-ת ]")}
_LM = None
ENC_CONFIG_SRC = "cyttic/trocr-hebrew-matan-exp7"
SUB, PROJ = 2, 512

_lock = threading.Lock()
_cache = {}
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _sinusoid(n, d):
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe


class _EncoderCTC(nn.Module):
    """Same module as in the exp32/exp33 notebooks (state-dict compatible). seq_layers > 0 adds
    the transformer over reading-order sub-frames (arm seqhead, exp33)."""

    def __init__(self, vit, n_classes, sub=SUB, proj=PROJ, seq_layers=0):
        super().__init__()
        self.vit = vit
        self.Hd, self.sub, self.proj_dim = vit.config.hidden_size, sub, proj
        self.proj = nn.Sequential(nn.Linear(4 * self.Hd, sub * proj), nn.GELU(), nn.Dropout(0.0))
        self.seq = None
        if seq_layers:
            self.register_buffer("pe", _sinusoid(6 * 24 * sub, proj), persistent=False)
            layer = nn.TransformerEncoderLayer(proj, nhead=8, dim_feedforward=4 * proj, dropout=0.0,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.seq = nn.TransformerEncoder(layer, num_layers=seq_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(proj)
        self.head = nn.Linear(proj, n_classes)

    def forward(self, pixel_values, cols=None):
        t = self.vit(pixel_values=pixel_values).last_hidden_state[:, 1:, :]
        B = t.shape[0]
        g = t.reshape(B, 24, 24, self.Hd).reshape(B, 6, 4, 24, self.Hd).permute(0, 1, 3, 2, 4)
        g = g.reshape(B, 6 * 24, 4 * self.Hd)
        y = self.proj(g).reshape(B, 6 * 24 * self.sub, self.proj_dim)
        if self.seq is not None:
            T = y.shape[1]
            pad = (torch.arange(T, device=y.device)[None, :] >= (cols.to(y.device) * self.sub)[:, None]) \
                if cols is not None else None
            y = self.seq(y + self.pe[:T].to(y.dtype), src_key_padding_mask=pad)
        return F.log_softmax(self.head(self.norm(y)).float(), dim=-1)


def _preprocess(image):
    """exp7's HebrewBlockProcessor (AUTOCROP=False) + number of 16-px columns in use.
    A line wider than the container (6 x 384 px at 64 px height) is squeezed horizontally to fit, not cut off."""
    image = ImageOps.mirror(image.convert("RGB")); w, h = image.size
    nw = min(6 * 384, max(1, round(w * 64 / h))); image = image.resize((nw, 64), Image.LANCZOS)
    cont = Image.new("RGB", (384, 384), (255, 255, 255)); arr = np.array(image); sx = dx = dy = 0
    while sx < nw and dy < 384:
        cw = min(nw - sx, 384 - dx); cont.paste(Image.fromarray(arr[:, sx:sx + cw]), (dx, dy))
        sx += cw; dx += cw
        if dx >= 384:
            dx = 0; dy += 64
    t = torch.tensor(np.array(cont), dtype=torch.float32).permute(2, 0, 1) / 255.0
    return (t - 0.5) / 0.5, math.ceil(min(nw, 6 * 384) / 16)


def _load(name):
    repo = MODELS[name]
    with _lock:
        if repo in _cache:
            return _cache[repo]
        global _LM
        from safetensors.torch import load_file
        from transformers import VisionEncoderDecoderConfig, ViTModel

        path = snapshot_download(repo)
        with open(os.path.join(path, "charset.json"), encoding="utf-8") as fh:
            chars = json.load(fh)["chars"]                # chars[k] = class k; chars[0] = "" (blank)
        assert chars[0] == ""
        # the encoder architecture comes from the checkpoint the run started from (exp35+ record
        # it in results.json; older runs are all exp7's ViT-base)
        enc_src = ENC_CONFIG_SRC
        if os.path.exists(os.path.join(path, "results.json")):
            with open(os.path.join(path, "results.json")) as fh:
                enc_src = json.load(fh).get("encoder_source", ENC_CONFIG_SRC)
        enc_cfg = VisionEncoderDecoderConfig.from_pretrained(os.path.dirname(
            hf_hub_download(enc_src, "config.json"))).encoder
        state = load_file(os.path.join(path, "model.safetensors"))
        seq_layers = len({k.split(".")[2] for k in state if k.startswith("seq.layers.")})   # 0 = linear head
        model = _EncoderCTC(ViTModel(enc_cfg, add_pooling_layer=False), len(chars), seq_layers=seq_layers)
        model.load_state_dict(state, strict=True)
        model.to(_device).eval()
        if _LM is None:
            _LM = charlm.CharKN.load(LM_PATH)
        _cache[repo] = (model, chars, _LM)
        return _cache[repo]


def _decode(lp, n, chars, lm, model_name):
    """One line: (T, C) log-probs -> (text, confidence); for a RESCORE model the text is the n-best list."""
    cfg = DECODE["punct" if model_name in PUNCT_DECODER else "plain"]
    if model_name in RESCORE:
        return ctc_decode.beam_search(lp, n, chars, lm=lm, beam=RESCORE[model_name]["beam"], nbest=True, **cfg), ctc_decode.confidence(lp, n)
    return ctc_decode.beam_search(lp, n, chars, lm=lm, beam=12, **cfg), ctc_decode.confidence(lp, n)


@torch.no_grad()
def _pll(texts, bs=512):
    """DictaBERT pseudo-log-likelihood of each text -> [(sum of ln p over word pieces, number of word pieces)].
    All masked copies of all texts are packed into padded batches, sorted by length."""
    global _MLM
    with _lock:
        if _MLM is None:
            from transformers import AutoModelForMaskedLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained("dicta-il/dictabert")
            mlm = AutoModelForMaskedLM.from_pretrained("dicta-il/dictabert").to(_device).eval()
            _MLM = (tok, mlm.half() if _device == "cuda" else mlm)
    tok, mlm = _MLM
    enc = tok(list(texts), add_special_tokens=True)["input_ids"]
    rows = sorted(((h, p) for h, ids in enumerate(enc) for p in range(1, len(ids) - 1)), key=lambda r: len(enc[r[0]]))
    tot = [0.0] * len(enc)
    for s in range(0, len(rows), bs):
        b = rows[s:s + bs]; L = max(len(enc[h]) for h, _ in b)
        x = torch.full((len(b), L), tok.pad_token_id); am = torch.zeros((len(b), L), dtype=torch.long)
        for i, (h, p) in enumerate(b):
            ids = enc[h]; x[i, :len(ids)] = torch.tensor(ids); am[i, :len(ids)] = 1; x[i, p] = tok.mask_token_id
        pos = torch.tensor([p for _, p in b]); tgt = torch.tensor([enc[h][p] for h, p in b])
        lo = mlm(input_ids=x.to(_device), attention_mask=am.to(_device)).logits[torch.arange(len(b)), pos.to(_device)].float().log_softmax(-1)
        for (h, _), v in zip(b, lo[torch.arange(len(b)), tgt.to(_device)].cpu().tolist()):
            tot[h] += v
    return [(tot[i], len(enc[i]) - 2) for i in range(len(enc))]


def _rescore(nbests, model_name):
    """n-best lists [(text, fused score)] -> best text per line by fused score + lam * PLL + mu * n."""
    cfg = RESCORE[model_name]
    texts = sorted({t for nb in nbests for t, _ in nb})
    P = dict(zip(texts, _pll(texts)))
    return [max(nb, key=lambda h: h[1] + cfg["lam"] * P[h[0]][0] + cfg["mu"] * P[h[0]][1])[0] for nb in nbests]


TTA_SCALES = (1.0, 0.82, 1.22)          # horizontal rescalings for test-time augmentation


def _to_rgb(image):
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=image.split()[3])
        return bg
    return image.convert("RGB")


@torch.no_grad()
def read_batch(images, model_name: str, tta: bool = False, bs: int = 16):
    """Read many line images at once -> (texts, confidences). Same decoding as run();
    tta=True reads each line at 3 horizontal scales and keeps the most confident non-empty
    reading (confidence = mean best-path probability over emitting frames); for a RESCORE model the
    n-best lists of the 3 scales are pooled and the rescorer picks the text."""
    model, chars, lm = _load(model_name)
    imgs = [_to_rgb(im) for im in images]
    best_t, best_c = [""] * len(imgs), [-1.0] * len(imgs)
    best_nb = [None] * len(imgs)
    for sc in (TTA_SCALES if tta else (1.0,)):
        views = imgs if sc == 1.0 else [im.resize((max(8, int(im.width * sc)), im.height), Image.BICUBIC) for im in imgs]
        for s in range(0, len(views), bs):
            pre = [_preprocess(v) for v in views[s:s + bs]]
            px = torch.stack([p for p, _ in pre]).to(_device); cols = torch.tensor([c for _, c in pre])
            with torch.autocast("cuda", dtype=torch.float16, enabled=_device == "cuda"):
                lp = model(px, cols).float().cpu().numpy()
            out = [_decode(lp[j], int(cols[j]) * SUB, chars, lm, model_name) for j in range(len(pre))]
            for j, (t, c) in enumerate(out):
                k = s + j; nb = None
                if isinstance(t, list):          # RESCORE model: the n-best lists of ALL scales are pooled for pass 2
                    nb, t = t, t[0][0]           # (same text -> best fused score); top-1 still sets the confidence
                    pool = best_nb[k] if best_nb[k] is not None else {}
                    for h, v in nb:
                        pool[h] = max(v, pool.get(h, -1e18))
                    best_nb[k] = pool
                if best_c[k] < 0 or (t.strip() and (not best_t[k].strip() or c > best_c[k])):
                    best_t[k], best_c[k] = t, float(c)
    if model_name in RESCORE and imgs:
        best_t = _rescore([list(p.items()) for p in best_nb], model_name)
    best_c = [0.0 if not re.search(r"[א-ת]", t) else c for t, c in zip(best_t, best_c)]
    return best_t, best_c


@torch.no_grad()
def run(image: Image.Image, model_name: str, beams: int = 4):
    """Return (text, confidence): our beam-12 + our char LM; confidence = mean best-path
    probability over emitting frames. A RESCORE model (DictaBERT) reads the line at the 3 TTA scales with the n-best lists
    pooled (read_batch): the best setting on HHD validation (2.59 vs 2.75 at one scale)."""
    if model_name in RESCORE:
        (text,), (conf,) = read_batch([image], model_name, tta=True)
        print(f"[{model_name}] size={image.size} tta=pooled result={text!r} confidence={conf:.3f}", flush=True)
        return text, conf
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=image.split()[3])
        image = bg
    model, chars, lm = _load(model_name)
    px, cols = _preprocess(image)
    with torch.autocast("cuda", dtype=torch.float16, enabled=_device == "cuda"):
        lp = model(px.unsqueeze(0).to(_device), torch.tensor([cols])).float().cpu().numpy()[0]
    text, conf = _decode(lp, cols * SUB, chars, lm, model_name)
    if not re.search(r"[א-ת]", text):
        conf = 0.0
    print(f"[{model_name}] size={image.size} beams={beams} result={text!r} confidence={conf:.3f}", flush=True)
    return text, conf
