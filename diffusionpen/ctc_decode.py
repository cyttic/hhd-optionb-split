# -*- coding: utf-8 -*-
"""CTC decoding -- our own implementation: best path, and prefix beam search with shallow fusion
of a character LM (Graves 2006; Hannun et al. 2014).

Prefix beam search keeps, for every candidate prefix, two log-probabilities: the paths ending in
a blank (pb) and in its last character (pnb), so repeated characters are merged exactly as CTC
defines. When a prefix is extended by a character c, the fused score adds
    alpha * ln P_LM(c | prefix) + beta          (beta = per-character length bonus)
Punctuation-aware fusion (`lm_only`): the LM scores only the characters matching `lm_only`
(e.g. Hebrew letters and space); every other character (punctuation, digits, Latin) gets the
flat bonus `other_bonus` (default: beta, the same length bonus) instead, and is removed from the context the LM sees -- so the image,
not the LM, decides it.

Per frame only characters with ln p > `min_logp` (at most `top_k`) are expanded, which makes the
mostly-blank frames almost free.
"""

import math
import re

import numpy as np

NEG = -1e30


def _lse(a, b):
    if a < b:
        a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


def greedy(logprobs, length, chars, blank=0):
    """logprobs (T, C) for one line -> best-path text."""
    best = np.asarray(logprobs[:length]).argmax(-1)
    out, prev = [], blank
    for k in best.tolist():
        if k != prev and k != blank:
            out.append(chars[k])
        prev = k
    return "".join(out)


def confidence(logprobs, length, blank=0):
    """Mean best-path probability over the frames that emit a character (0 if none)."""
    lp = np.asarray(logprobs[:length]); best = lp.argmax(-1)
    keep = [t for t in range(len(best)) if best[t] != blank and (t == 0 or best[t] != best[t - 1])]
    return float(np.exp(lp[keep, best[keep]]).mean()) if keep else 0.0


def beam_search(logprobs, length, chars, lm=None, alpha=0.4, beta=0.6, beam=12, top_k=8,
                min_logp=-12.0, lm_only=None, other_bonus=None, blank=0, nbest=False):
    """logprobs (T, C) natural-log CTC posteriors for one line -> decoded text
    (nbest=True: all final beams [(text, fused score)], best first -- for a second-pass rescorer).
    chars[k] is the character of class k (chars[blank] unused). `lm_only` is a regex: when set,
    only matching characters are LM-scored (see module docstring)."""
    lp = np.asarray(logprobs[:length], np.float64)
    if other_bonus is None:
        other_bonus = beta                         # non-LM characters still get the length bonus
    only = re.compile(lm_only) if lm_only else None
    strip = (lambda s: re.sub(r" +", " ", re.sub(f"(?!{lm_only}).", "", s))) if only else (lambda s: s)
    lm_cache = {}

    def fuse(prefix, c):
        if lm is None:
            return 0.0
        if only is not None and not only.match(c):
            return other_bonus
        key = (prefix[-12:], c)
        v = lm_cache.get(key)
        if v is None:
            v = alpha * lm.logprob(strip(prefix), c) + beta
            lm_cache[key] = v
        return v

    beams = {"": (0.0, NEG)}                       # prefix -> (ln p ending in blank, ending in char)
    for t in range(lp.shape[0]):
        row = lp[t]
        cand = np.argpartition(row, -top_k)[-top_k:]
        cand = [int(k) for k in cand if row[k] > min_logp]
        nxt = {}
        for prefix, (pb, pnb) in beams.items():
            ptot = _lse(pb, pnb)
            for k in cand:
                p = row[k]
                if k == blank:
                    b, nb = nxt.get(prefix, (NEG, NEG))
                    nxt[prefix] = (_lse(b, ptot + p), nb)
                    continue
                c = chars[k]
                if prefix and c == prefix[-1]:
                    # same char again: without a blank in between it continues the same symbol
                    b, nb = nxt.get(prefix, (NEG, NEG))
                    nxt[prefix] = (b, _lse(nb, pnb + p))
                    src = pb                           # a new copy needs a blank in between
                else:
                    src = ptot
                if src <= NEG:
                    continue
                ext = prefix + c
                b, nb = nxt.get(ext, (NEG, NEG))
                nxt[ext] = (b, _lse(nb, src + p + fuse(prefix, c)))
        beams = dict(sorted(nxt.items(), key=lambda kv: _lse(*kv[1]), reverse=True)[:beam]) or {"": (0.0, NEG)}
    if nbest:
        return sorted(((p, _lse(*s)) for p, s in beams.items()), key=lambda x: -x[1])
    return max(beams.items(), key=lambda kv: _lse(*kv[1]))[0]
