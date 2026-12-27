# -*- coding: utf-8 -*-
"""
A 250k BYP corpus whose mean words-per-line is near LLMGen's, with BYP's own spread.

Plain BYP sentences average 6.0 words against LLMGen's 8.1, and filtering cannot close the
gap: the pool has too few 7-9-word lines (an exact match caps at ~100k lines). So the
candidate pool is widened with two kinds of line built from the same Ben-Yehuda text,
under the same character rules as build_byp_punct.py (whose helpers this reuses):

  sentence  a whole sentence of 1-12 words, as in sentences_byp_punct.txt
  clause    a piece of a >12-word sentence, cut after , ; : or before a dash and packed
            greedily into 6-12 words (the sentences build_byp_punct.py had to drop)
  joined    2+ consecutive short sentences of one paragraph packed into <=12 words,
            keeping each sentence's own final mark

Then per-length quotas are set by tilting the pool's own length distribution towards longer
lines until its mean is --target-mean (default 8.0, near LLMGen's 8.05) -- the mean moves,
BYP's natural spread is kept rather than copying LLMGen's histogram -- and candidates are
drawn at random (seed 42) until every quota is full, exactly --n lines in total. Each source sentence
is used at most once, so no text appears both alone and inside a joined line, and exact
duplicate lines are skipped.

Output (document order):
    sentences_byp_punct_250k_lenmatched.txt       the corpus
    sentences_byp_punct_250k_lenmatched.tsv       same lines + their kind (sentence/clause/joined)
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse
import math
import collections
import glob
import random
import re

import build_byp_punct as B

ROOT = FILES
MAX_WORDS = 12
CLAUSE_MIN = 6
CLAUSE_SPLIT = re.compile(r"(?<=[,;:])\s+|\s+(?=-\s)")


def valid(s):
    return (B.HAS_HEB.search(s) and all(ch in B.ALLOWED_CHARS for ch in s)
            and not B.GLUED_NUMBER.search(s) and len(s) >= 4)


def clauses(s):
    parts = [p.strip() for p in CLAUSE_SPLIT.split(s) if p.strip()]
    out, cur = [], []
    for p in parts:
        if cur and len(" ".join(cur + [p]).split()) > MAX_WORDS:
            out.append(" ".join(cur))
            cur = []
        cur.append(p)
    if cur:
        out.append(" ".join(cur))
    for c in out:
        c = c.rstrip(",;:").strip()
        c = re.sub(r"^-\s+", "", c)                    # piece that began at a mid-sentence dash
        c = B.strip_unmatched_quotes(c)
        if CLAUSE_MIN <= len(c.split()) <= MAX_WORDS and valid(c):
            yield c


def candidates(files):
    """(line, kind, source-sentence ids) for every candidate line, in document order."""
    sid = 0
    for f in files:
        text = B.normalize(open(f, encoding="utf-8", errors="ignore").read())
        for para in B.paragraphs(text):
            if "&nbsp;" in para or "↩" in para:
                continue
            short = []                                  # (sid, sentence) run of short ones
            for s in B.sentences(para):
                sid += 1
                if not valid(s):
                    short = []                          # never join across a rejected sentence
                    continue
                n = len(s.split())
                if n > MAX_WORDS:
                    for j, c in enumerate(clauses(s)):     # pieces don't overlap: own ids
                        yield c, "clause", ((sid, j),)
                    short = []
                    continue
                yield s, "sentence", (sid,)
                short.append((sid, s))
                # every run of >=2 consecutive short sentences ending here that fits
                for k in range(len(short) - 2, -1, -1):
                    group = short[k:]
                    line = " ".join(x for _, x in group)
                    if len(line.split()) > MAX_WORDS:
                        break
                    yield line, "joined", tuple(i for i, _ in group)


def quotas(n, cands, target_mean):
    """Per-length quotas that keep the pool's own shape, tilted towards longer lines.

    p(k) is proportional to pool(k) * exp(beta * k), with beta found by bisection so the
    mean is target_mean. Unlike copying LLMGen's histogram, this keeps BYP's natural spread
    -- the mean moves near LLMGen's, the distribution stays BYP's.
    """
    pool = collections.Counter(len(line.split()) for line, _, _ in cands)

    def dist(beta):
        w = {k: v * math.exp(beta * k) for k, v in pool.items()}
        z = sum(w.values())
        return {k: x / z for k, x in w.items()}

    lo, hi = -5.0, 5.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if sum(k * p for k, p in dist(mid).items()) < target_mean:
            lo = mid
        else:
            hi = mid
    raw = {k: n * p for k, p in dist(lo).items()}
    q = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - q[k], reverse=True)[: n - sum(q.values())]:
        q[k] += 1                                        # largest remainder -> exactly n
    return q


def main(args):
    files = sorted(glob.glob(f"{args.infile}/*.txt"))
    cands = list(candidates(files))
    kinds = collections.Counter(k for _, k, _ in cands)
    print(f"candidates: {len(cands):,}  " + ", ".join(f"{k} {v:,}" for k, v in kinds.items()))

    quota = quotas(args.n, cands, args.target_mean)
    order = list(range(len(cands)))
    random.Random(args.seed).shuffle(order)
    used, seen, filled, chosen = set(), set(), collections.Counter(), []
    for i in order:
        line, kind, ids = cands[i]
        n = len(line.split())
        if filled[n] >= quota.get(n, 0) or line in seen or any(x in used for x in ids):
            continue
        used.update(ids); seen.add(line); filled[n] += 1; chosen.append(i)
    short = {k: quota[k] - filled[k] for k in quota if filled[k] < quota[k]}
    assert not short, f"not enough candidates for lengths {short}"

    chosen.sort()
    with open(args.out + ".txt", "w", encoding="utf-8") as ft, \
         open(args.out + ".tsv", "w", encoding="utf-8") as fk:
        fk.write("text\tkind\n")
        for i in chosen:
            ft.write(cands[i][0] + "\n")
            fk.write(f"{cands[i][0]}\t{cands[i][1]}\n")

    words = [len(cands[i][0].split()) for i in chosen]
    mix = collections.Counter(cands[i][1] for i in chosen)
    mean = sum(words) / len(words)
    sd = (sum((w - mean) ** 2 for w in words) / len(words)) ** 0.5
    print(f"kept {len(chosen):,} lines, words/line mean {mean:.2f} SD {sd:.2f}")
    print("mix: " + ", ".join(f"{k} {v:,} ({100 * v / len(chosen):.1f}%)" for k, v in mix.most_common()))
    print(f"output: {args.out}.txt  (+ .tsv with kinds)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="infile", default=(FILES + "/benyehuda_texts"))
    p.add_argument("--target-mean", type=float, default=8.0,
                   help="words/line mean to tilt towards (LLMGen: 8.05); the shape stays BYP's")
    p.add_argument("--out", default=f"{ROOT}/sentences_byp_punct_250k_lenmatched")
    p.add_argument("--n", type=int, default=250_000)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
