# -*- coding: utf-8 -*-
"""Bigram human-font datasets: the same 10 handwriting styles as render_human10_unigram.py (participants 01-10 of
letter-scan-extractor/fonts_new) x 25,000 lines = 250,000 lines per corpus (BYP, LLMGen), but the letters come from the VERIFIED
DiffusionPen bigram bank $REPO/diffusionpen/bank_new10/ptNN/ (style ptNN = participant_NN).

Per Hebrew word: tiled into bank bigrams, choosing the tiling with the MOST bank bigrams (a random one of the unit's verified images).
Every letter NOT covered by a bank bigram (a bigram the bank lacks -> its 2 letters; the odd letter of a word) is a UNIGRAM from the
participant's own TTF; punctuation, digits and geresh/gershayim are TTF unigrams too. TTF glyphs get the unigram renderer's jitter
(random one of the 3 QA-passed repetitions, scale x U(0.94,1.06), baseline U(-0.03,0.03) x size, rotation U(-3,3) deg) and are scaled so
the participant's x-height equals the bank's (22 px, rows 15-37 of the 64 px bank frame, baseline row 37 -- identical for all 10 styles).
Spacing: 2-8 px between pieces of a word, 24-40 px between words. Layout via the Unicode bidi algorithm (numbers stay left-to-right).
Then exactly as the unigram set: crop to ink, width = 22.9 px/char x U(0.85,1.2), 64 px high, wider than 2304 px -> replaced from reserve.

Text = IDENTICAL to render_human10_unigram.py (participant p renders the 25,000 sentences of WebFonts font p; same per-participant reserve),
output shard j holds 2,500 lines of every participant. Columns {image, text, style = participant_XX}.

    python render_human10_bigram.py --preview
    python render_human10_bigram.py            # both corpora
-> $DATA/heb_human10bi_<byp|llmgen>_250k/train-0000j-of-00010.parquet
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse, glob, io, json, os, random, re
from multiprocessing import Pool

import numpy as np
from bidi.algorithm import get_display
from PIL import Image, ImageChops, ImageDraw, ImageFont

import render_human10_unigram as U
R = U.R

OUT = (DATA + "/heb_human10bi_{corpus}_250k")
BANK = (REPO + "/diffusionpen/bank_new10")
CH, BASELINE, XHEIGHT = 64, 37, 22          # bank frame geometry (measured: x-height letters span rows 15-37 in every style)
XLETTERS = "אבגהחטמסעתשר"                    # no ascender / descender: used to measure the TTF x-height
TOKEN = re.compile(r"[א-ת]+|\s|.")
_BANK, _SIZE, _FONT = {}, {}, {}


def bank(who):
    """{bigram: [L images]} of the participant's verified bank (bigrams only; singles are taken from the TTF)."""
    if who not in _BANK:
        d = {}
        for ud in glob.glob(os.path.join(BANK, "pt" + who.split("_")[1], "[0-9]*_*")):
            u = os.path.basename(ud).split("_", 1)[1]
            ims = [Image.open(p).convert("L") for p in sorted(glob.glob(os.path.join(ud, "v*.png")))]
            if len(u) == 2 and ims: d[u] = ims
        _BANK[who] = d
    return _BANK[who]


def font(path, s):
    if (path, s) not in _FONT: _FONT[(path, s)] = ImageFont.truetype(path, s)
    return _FONT[(path, s)]


def base_size(who):
    """TTF point size at which the participant's median x-height letter is XHEIGHT px tall."""
    if who not in _SIZE:
        hs = [font(p, 100).getbbox(c, anchor="ls") for p, _ in R.fonts()[who] for c in XLETTERS]
        _SIZE[who] = 100 * XHEIGHT / float(np.median([b[3] - b[1] for b in hs]))
    return _SIZE[who]


def hcrop(im, thr=200):
    c = np.where((np.asarray(im) < thr).any(0))[0]
    return im.crop((int(c[0]), 0, int(c[-1]) + 1, im.height)) if len(c) else None


def ttf_piece(who, ch, rng):
    """One TTF unigram in a bank-compatible 64 px frame (baseline row 37), same jitter as the unigram renderer."""
    path = rng.choice(R.good_reps(who, ch))
    s = max(8, int(base_size(who) * rng.uniform(0.94, 1.06)))
    f = font(path, s); bb = f.getbbox(ch, anchor="ls")
    if bb[2] - bb[0] <= 0: return None
    g = Image.new("L", (bb[2] - bb[0] + 6, bb[3] - bb[1] + 6), 255)
    ImageDraw.Draw(g).text((3 - bb[0], 3 - bb[1]), ch, font=f, fill=0, anchor="ls")
    h0 = g.height; g = g.rotate(rng.uniform(-3, 3), resample=Image.BICUBIC, expand=True, fillcolor=255)
    y = BASELINE + bb[1] - 3 - (g.height - h0) // 2 + int(rng.uniform(-0.03, 0.03) * s)
    frame = Image.new("L", (g.width, CH), 255)
    frame.paste(g, (0, y), mask=Image.eval(g, lambda v: 255 - v))
    return hcrop(frame)


def tile(word, units):
    """Logical-order segmentation of a Hebrew word with the most bank bigrams; the rest are single TTF letters."""
    n = len(word); cost = [0.0] + [1e9] * n; bk = [0] * (n + 1)
    for i in range(n):
        if i + 2 <= n and word[i:i + 2] in units and cost[i] + 1 < cost[i + 2]: cost[i + 2], bk[i + 2] = cost[i] + 1, 2
        if cost[i] + 1.5 < cost[i + 1]: cost[i + 1], bk[i + 1] = cost[i] + 1.5, 1
    segs, i = [], n
    while i > 0: segs.append(word[i - bk[i]:i]); i -= bk[i]
    return segs[::-1]


def render_line(text, who, seed):
    """-> (png, label, who, stats) or None. stats = [letters from bank bigrams, letters from TTF, non-letters from TTF]."""
    rng = random.Random(seed); units = bank(who); st = [0, 0, 0]
    pieces, space = [], False                                     # (image, gap before it)
    for m in TOKEN.finditer(get_display(R.to_glyphs(text), base_dir="R")):
        tok = m.group()
        if tok.isspace(): space = True; continue
        if "א" <= tok[0] <= "ת":
            ims = []
            for seg in reversed(tile(tok[::-1], units)):         # visual run = reversed logical word; place its pieces left to right
                if len(seg) == 2: pool = units[seg]; ims.append(pool[rng.randrange(len(pool))]); st[0] += 2
                else: ims.append(ttf_piece(who, seg, rng)); st[1] += 1
        else:
            ims = [ttf_piece(who, tok, rng)]; st[2] += 1
        for im in ims:
            if im is None: continue
            gap = 0 if not pieces else rng.randint(24, 40) if space else rng.randint(2, 8)
            pieces.append((im, gap)); space = False
    if not pieces: return None
    W = sum(im.width + g for im, g in pieces) + 40
    canvas = Image.new("L", (W, CH), 255); x = 20
    for im, g in pieces:
        x += g; box = (x, 0, x + im.width, CH)
        canvas.paste(ImageChops.darker(canvas.crop(box), im), box); x += im.width
    a = np.asarray(canvas); ys, xs = np.where(a < 200)
    if len(ys) == 0: return None
    line = canvas.crop((max(0, xs.min() - 4), max(0, ys.min() - 4), min(W, xs.max() + 5), min(CH, ys.max() + 5)))
    label = R.canonical(text)
    new_w = int(round(R.DENSITY * len(label) * rng.uniform(0.85, 1.2)))
    if new_w > R.MAX_W or new_w < 16: return None
    line = line.resize((new_w, R.H), Image.LANCZOS)
    b = io.BytesIO(); line.save(b, "PNG")
    return b.getvalue(), label, who, st


def _job(args):
    i, text, who, seed = args
    return render_line(text, who, seed * 1_000_003 + i)


def main(a):
    from datasets import Dataset, Features, Image as HfImage, Value
    feats = Features({"image": HfImage(), "text": Value("string"), "style": Value("string")})
    for corpus in (["byp", "llmgen"] if a.corpus == "both" else [a.corpus]):
        texts = [U.block_texts(corpus, k) for k in range(10)]
        used = {t for b in texts for t in b}
        reserve = U.reserve_pool(corpus, used, a.seed)            # same reserve as the unigram set
        out = OUT.format(corpus=corpus); os.makedirs(out, exist_ok=True)
        print(f"[{corpus}] 10 blocks x {U.PER} lines", flush=True)
        if a.preview:
            rows = []
            for p in range(10):
                for t in range(2):
                    r = _job((p * U.PER + t, texts[p][t], U.WHO[p], a.seed))
                    if r: rows.append(r); print(p + 1, r[3], r[1])
            ims = [Image.open(io.BytesIO(r[0])) for r in rows]
            Wd = max(im.width for im in ims); sheet = Image.new("L", (Wd, 76 * len(ims)), 255)
            for k, im in enumerate(ims): sheet.paste(im, (Wd - im.width, 76 * k))
            sheet.save(os.path.join(out, "preview.png")); print("->", os.path.join(out, "preview.png")); continue
        skipped = [0] * 10; rptr = [0] * 10; stats = {w: [0, 0, 0] for w in U.WHO}
        with Pool(a.procs) as pool:
            for j in range(U.SHARDS):
                shard_path = os.path.join(out, f"train-{j:05d}-of-{U.SHARDS:05d}.parquet")
                if a.resume and os.path.exists(shard_path):
                    print(f"[{corpus}] shard {j + 1}/{U.SHARDS}: exists, skipped", flush=True); continue
                rows = []
                for p in range(10):
                    base = j * U.PS; want = U.PS
                    res = pool.map(_job, [(p * U.PER + base + t, texts[p][base + t], U.WHO[p], a.seed) for t in range(want)], chunksize=50)
                    got = [r for r in res if r]; skipped[p] += want - len(got)
                    while len(got) < want:                               # top up from this participant's own reserve
                        need = want - len(got); lo = p * U.RESERVE + rptr[p]; take = reserve[lo: lo + need + 50]; rptr[p] += len(take)
                        assert take, f"reserve of participant {p + 1} exhausted"
                        r2 = pool.map(_job, [(10_000_000 + lo + t, s, U.WHO[p], a.seed) for t, s in enumerate(take)], chunksize=20)
                        got += [r for r in r2 if r][:need]
                    for r in got: stats[r[2]] = [x + y for x, y in zip(stats[r[2]], r[3])]
                    rows += got
                random.Random(a.seed + j).shuffle(rows)
                ds = Dataset.from_dict({"image": [{"bytes": r[0], "path": None} for r in rows], "text": [r[1] for r in rows],
                                        "style": [r[2] for r in rows]}, features=feats)
                ds.to_parquet(shard_path + ".tmp"); os.replace(shard_path + ".tmp", shard_path)
                print(f"[{corpus}] shard {j + 1}/{U.SHARDS}: {len(rows)} lines | skipped so far {sum(skipped)} (reserve used {sum(rptr)})", flush=True)
        share = {w: {"bank_bigram_letters": s[0], "ttf_letters": s[1], "ttf_punct_digits": s[2],
                     "bank_letter_share": round(s[0] / max(1, s[0] + s[1]), 4)} for w, s in stats.items()}
        for w, s in share.items(): print(f"  {w}: {100 * s['bank_letter_share']:.1f}% of letters from bank bigrams", flush=True)
        json.dump({"corpus": corpus, "writers": U.WHO, "per_writer": U.PER, "rows": U.PER * 10, "seed": a.seed, "bank": BANK,
                   "skipped_replaced_from_reserve": sum(skipped), "source_share" + ("" if not a.resume else "_resumed_shards_only"): share,
                   "renderer": "render_human10_bigram.py (bank bigrams + TTF unigrams for missing bigrams, odd letters, punctuation, digits)",
                   "text": "identical to heb_human10uni (paired with heb_webfonts10mix, writer p = font p block)"},
                  open(os.path.join(out, "render_meta.json"), "w"), indent=1)
        print("done", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="both", choices=["both", "byp", "llmgen"])
    p.add_argument("--seed", type=int, default=42); p.add_argument("--procs", type=int, default=12); p.add_argument("--preview", action="store_true"); p.add_argument("--resume", action="store_true")
    main(p.parse_args())
