# -*- coding: utf-8 -*-
"""100k synthetic Hebrew handwriting lines from ALL 11 cropped-handwriting writers (33 fonts:
participant_01..11, each with 3 handwritten repetitions of every character) for exp36.

  fonts   $FONTS_ROOT/participants/participant_XX{,_r2,_r3}.ttf
          (participant_XX.ttf = repetition 1). All 33 cover the same 50 symbols: 27 letters,
          digits, ! ( ) , - . / : ; ? and the handwritten gershayim/geresh, plus space.
  text    sentences_llm3.txt (LLMGen3: modern Hebrew with its natural punctuation and numbers);
          lines with a symbol the fonts lack are skipped; lines that also occur in HHD, SCE or
          the ivrit.ai benchmark are excluded; 100,000 lines drawn at random (seed 42).

Per line: one writer. Per CHARACTER: a random one of that writer's 3 repetitions + jitter
(scale x U(0.94,1.06), baseline U(-0.03,0.03) x size, rotation U(-3,3) deg, advance x
U(0.95,1.08); word gaps x U(0.8,1.3)). Glyph QA: a repetition that is a clear outlier against the
same writer's other two (a scribble, a partial stroke) is never used for that character. Layout via the Unicode bidi algorithm (numbers stay
left-to-right). ASCII " and ' are drawn with the handwritten gershayim/geresh; labels keep ASCII.
64 px high, width matched to HHD's 22.9 px/char x U(0.85,1.2); wider than 2304 px -> skipped.
Written shard by shard (10k lines) to keep memory low.

    python rendering/render_hhf11_llm3.py --preview
    python rendering/render_hhf11_llm3.py
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse
import glob
import io
import math
import os
import random
import re
import sys
from multiprocessing import Pool

import numpy as np
from bidi.algorithm import get_display
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

FONTS_DIR = (FONTS_ROOT + "/participants")
CORPUS = (FILES + "/sentences_llm3.txt")
OUT_DIR = (DATA + "/heb_synth_hhf11_llm3_100k")
H, MAX_W, DENSITY, SIZE, SHARD = 64, 2304, 22.9, 64, 10_000


def canonical(text):
    return re.sub(r"\s+", " ", text.replace("״", '"').replace("׳", "'")).strip()


def to_glyphs(text):
    return canonical(text).replace('"', "״").replace("'", "׳")


_F = {}


def fonts():
    """{participant: [(path, cmap) x 3 repetitions]}"""
    if not _F:
        for p in sorted(glob.glob(os.path.join(FONTS_DIR, "participant_*.ttf"))):
            who = re.match(r"(participant_\d+)", os.path.basename(p)).group(1)
            _F.setdefault(who, []).append((p, {chr(c) for c in TTFont(p).getBestCmap()}))
        assert all(len(v) == 3 for v in _F.values()), {k: len(v) for k, v in _F.items()}
    return _F


def _glyph_stats(path, ch):
    F = ImageFont.truetype(path, 64); bb = F.getbbox(ch, anchor="ls")
    w, h = max(1, bb[2] - bb[0]), max(1, bb[3] - bb[1])
    im = Image.new("L", (w + 8, h + 8), 255)
    ImageDraw.Draw(im).text((4 - bb[0], 4 - bb[1]), ch, font=F, fill=0, anchor="ls")
    return int((np.array(im) < 128).sum()), w, h


_OK = {}


def good_reps(who, ch):
    """Glyph QA: a repetition is dropped for a character when it is an outlier against the same
    writer's other two (ink < 0.45x or > 2.2x their median, height < 0.55x, width > 1.9x) --
    e.g. a scribble instead of a letter. At least one repetition always stays."""
    key = (who, ch)
    if key not in _OK:
        reps = fonts()[who]
        if ch == " " or len(reps) < 3:
            _OK[key] = [p for p, _ in reps]
        else:
            st = [_glyph_stats(p, ch) for p, _ in reps]
            keep = []
            for i, (ink, w, h) in enumerate(st):
                o = [x for j, x in enumerate(st) if j != i]
                mi, mw, mh = (float(np.median([x[k] for x in o])) for k in range(3))
                if not (ink < 0.45 * mi or ink > 2.2 * mi or h < 0.55 * mh or w > 1.9 * mw):
                    keep.append(reps[i][0])
            _OK[key] = keep or [reps[0][0]]
    return _OK[key]


def covered_chars():
    return set.intersection(*[cm for reps in fonts().values() for _, cm in reps]) | {" "}


def held_out_texts():
    import charlm
    from datasets import concatenate_datasets, load_dataset
    held = set()
    for repo in ("cyttic/trocr-hebrew-matan", "cyttic/trocr-hebrew-human"):
        d = load_dataset(repo)
        held |= {charlm.normalize(t) for t in concatenate_datasets([d["train"], d["test"]])["text"]}
    held |= {charlm.normalize(t) for t in load_dataset("ivrit-ai/hebrew-handwriting-ocr-benchmark", "lines", split="test")["text"]}
    return held, charlm.normalize


def select_lines(n, seed):
    ok = covered_chars()
    held, norm = held_out_texts()
    pool, stats = [], {"read": 0, "uncovered": 0, "held_out": 0}
    for raw in open(CORPUS, encoding="utf-8"):
        t = raw.strip()
        if not t:
            continue
        stats["read"] += 1
        if not set(to_glyphs(t)) <= ok:
            stats["uncovered"] += 1
        elif norm(t) in held:
            stats["held_out"] += 1
        else:
            pool.append(t)
    random.Random(seed).shuffle(pool)
    stats["eligible"] = len(pool)
    return pool, stats


def render_line(text, seed):
    rng = random.Random(seed)
    who = rng.choice(sorted(fonts()))
    reps = fonts()[who]
    size = int(SIZE * rng.uniform(0.95, 1.05))
    visual = get_display(to_glyphs(text), base_dir="R")
    cache = {}

    def font(path, s):
        if (path, s) not in cache:
            cache[(path, s)] = ImageFont.truetype(path, s)
        return cache[(path, s)]

    W = int(size * 1.2 * len(visual)) + 40
    canvas = Image.new("L", (W, size * 3), 255)
    base, x = size * 2, 20
    for ch in visual:
        path = rng.choice(good_reps(who, ch))            # a random one of the writer's (QA-passed) repetitions
        if ch == " ":
            x += int(font(path, size).getlength(" ") * rng.uniform(0.8, 1.3)) or int(size * 0.3)
            continue
        s = max(8, int(size * rng.uniform(0.94, 1.06)))
        f = font(path, s)
        bb = f.getbbox(ch, anchor="ls")
        if bb[2] - bb[0] <= 0:
            continue
        g = Image.new("L", (bb[2] - bb[0] + 6, bb[3] - bb[1] + 6), 255)
        ImageDraw.Draw(g).text((3 - bb[0], 3 - bb[1]), ch, font=f, fill=0, anchor="ls")
        g = g.rotate(rng.uniform(-3, 3), resample=Image.BICUBIC, expand=True, fillcolor=255)
        dy = int(rng.uniform(-0.03, 0.03) * s)
        canvas.paste(g, (x + bb[0] - 3, base + bb[1] - 3 + dy), mask=Image.eval(g, lambda v: 255 - v))
        x += int(f.getlength(ch) * rng.uniform(0.95, 1.08))
    a = np.asarray(canvas)
    ys, xs = np.where(a < 200)
    if len(ys) == 0:
        return None
    line = canvas.crop((max(0, xs.min() - 4), max(0, ys.min() - 4), min(W, xs.max() + 5), min(canvas.height, ys.max() + 5)))
    label = canonical(text)
    new_w = int(round(DENSITY * len(label) * rng.uniform(0.85, 1.2)))
    if new_w > MAX_W or new_w < 16:
        return None
    line = line.resize((new_w, H), Image.LANCZOS)
    b = io.BytesIO(); line.save(b, "PNG")
    return b.getvalue(), label, who


def _job(args):
    i, text, seed = args
    return render_line(text, seed * 1_000_003 + i)


def main(a):
    pool_lines, stats = select_lines(a.n, a.seed)
    print(f"writers {sorted(fonts())} (3 repetitions each) | glyphs: {''.join(sorted(covered_chars()))}")
    print(f"corpus {stats}", flush=True)
    dropped = [(w, c, len(fonts()[w]) - len(good_reps(w, c))) for w in sorted(fonts()) for c in sorted(covered_chars() - {" "})]
    print("glyph QA, repetitions dropped:", [(w, c, n) for w, c, n in dropped if n], flush=True)
    os.makedirs(a.out, exist_ok=True)
    if a.preview:
        rows = [r for r in (_job((i, t, a.seed)) for i, t in enumerate(pool_lines[:12])) if r]
        ims = [Image.open(io.BytesIO(r[0])) for r in rows]
        Wd = max(im.width for im in ims); sheet = Image.new("L", (Wd, 76 * len(ims)), 255)
        for k, (im, r) in enumerate(zip(ims, rows)):
            sheet.paste(im, (Wd - im.width, 76 * k)); print(f"{k:2d} {r[2]:15s} {r[1]}")
        sheet.save(os.path.join(a.out, "preview.png")); print("->", os.path.join(a.out, "preview.png"))
        return
    from datasets import Dataset, Features, Image as HfImage, Value
    feats = Features({"image": HfImage(), "text": Value("string"), "style": Value("string")})
    k_total = math.ceil(a.n / SHARD); written, idx, skipped = 0, 0, 0
    with Pool(a.procs) as pool:
        for j in range(k_total):
            want = min(SHARD, a.n - written); res = []
            while len(res) < want and idx < len(pool_lines):
                take = pool_lines[idx: idx + (want - len(res)) + 200]
                out = pool.map(_job, [(idx + t, s, a.seed) for t, s in enumerate(take)], chunksize=100)
                idx += len(take)
                for r in out:
                    if r is None:
                        skipped += 1
                    elif len(res) < want:
                        res.append(r)
            ds = Dataset.from_dict({"image": [{"bytes": b, "path": None} for b, _, _ in res],
                                    "text": [t for _, t, _ in res], "style": [w for _, _, w in res]}, features=feats)
            ds.to_parquet(os.path.join(a.out, f"train-{j:05d}-of-{k_total:05d}.parquet"))
            written += len(res)
            print(f"  shard {j+1}/{k_total}: {len(res)} lines (total {written}, skipped too wide/empty {skipped})", flush=True)
    print(f"wrote {written} lines -> {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--preview", action="store_true")
    main(p.parse_args())
