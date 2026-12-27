# -*- coding: utf-8 -*-
"""Unigram human-font datasets: the 10 newest handwriting fonts (participants 01-10 of letter-scan-extractor/fonts_new, 3 handwritten
repetitions of every character each) x 25,000 lines = 250,000 lines per corpus (BYP, LLMGen).

Rendering = rendering/render_hhf11_llm3.py (imported, nothing re-implemented), i.e. the jitter that was used before: per CHARACTER a random one of the
writer's 3 repetitions (outlier repetitions removed by the glyph QA) + scale x U(0.94,1.06), baseline U(-0.03,0.03) x size, rotation U(-3,3) deg,
advance x U(0.95,1.08), word gaps x U(0.8,1.3); width = 22.9 px/char x U(0.85,1.2); 64 px high; lines wider than 2304 px are skipped.

Text = PAIRED with the WebFonts mix (build_webfonts10_mix.py): participant p renders the same 25,000 sentences that WebFonts font p renders (rows
[(p-1)*25000, p*25000) of the corpus). A line that cannot be rendered (too wide) is replaced by a line of a per-participant RESERVE drawn from the
bigger corpus (sentences_byp_punct.txt / sentences_llm3.txt, not in the 250k set, all glyphs covered). Output shard j holds 2,500 lines of every
participant. Columns {image, text, style = participant_XX}.

    python render_human10_unigram.py --preview
    python render_human10_unigram.py            # both corpora
-> $DATA/heb_human10uni_<byp|llmgen>_250k/train-0000j-of-00010.parquet

--noaug (used for the fitted unigram sets): NO jitter at all -- fixed font size, every glyph at
its own size, no rotation, no baseline shift, exact advances and word gaps, width = 22.9 px/char exactly. The only per-character choice
kept is WHICH of the writer's 3 handwritten repetitions is drawn (the writer's own variation, not an augmentation).
-> $DATA/heb_human10uninoaug_<byp|llmgen>_250k/  (same text, same reserve rule)
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse, glob, io, json, os, random, re, sys
from multiprocessing import Pool

import render_hhf11_llm3 as R
import pyarrow.parquet as pq
from PIL import Image

OUT = (DATA + "/heb_human10uni_{corpus}_250k")
SRC = (DATA + "/heb_webfont_{slug}_{corpus}")
FIT = {"byp": "sentences_byp_punct_250k_lenmatched_fit.txt", "llmgen": "sentences_llm3_250k_fit.txt"}
BIG = {"byp": "sentences_byp_punct.txt", "llmgen": "sentences_llm3.txt"}
FONTS = ["anka", "ellinia", "ktavyad-medium", "ktavyad-bold", "gveretlevin", "nachlaot", "refoyl", "solitreo", "playpen", "danayad"]   # text order of the mix
WHO = [f"participant_{i:02d}" for i in range(1, 11)]
PER, SHARDS, RESERVE = 25_000, 10, 4_000
PS = PER // SHARDS
ROOT = os.path.dirname(os.path.abspath(__file__))
_FULL = None
NOAUG = False
_NF = {}


def _font(path, size):
    if (path, size) not in _NF: _NF[(path, size)] = R.ImageFont.truetype(path, size)
    return _NF[(path, size)]


def render_line_noaug(text, seed):
    """R.render_line without any jitter (see --noaug): only the repetition choice per character is random."""
    rng = random.Random(seed)
    who = rng.choice(sorted(R.fonts())); size = R.SIZE
    visual = R.get_display(R.to_glyphs(text), base_dir="R")
    W = int(size * 1.2 * len(visual)) + 40
    canvas = Image.new("L", (W, size * 3), 255)
    base, x = size * 2, 20
    for ch in visual:
        path = rng.choice(R.good_reps(who, ch))
        f = _font(path, size)
        if ch == " ":
            x += int(f.getlength(" ")) or int(size * 0.3); continue
        bb = f.getbbox(ch, anchor="ls")
        if bb[2] - bb[0] <= 0: continue
        g = Image.new("L", (bb[2] - bb[0] + 6, bb[3] - bb[1] + 6), 255)
        R.ImageDraw.Draw(g).text((3 - bb[0], 3 - bb[1]), ch, font=f, fill=0, anchor="ls")
        canvas.paste(g, (x + bb[0] - 3, base + bb[1] - 3), mask=Image.eval(g, lambda v: 255 - v))
        x += int(f.getlength(ch))
    a = R.np.asarray(canvas); ys, xs = R.np.where(a < 200)
    if len(ys) == 0: return None
    line = canvas.crop((max(0, xs.min() - 4), max(0, ys.min() - 4), min(W, xs.max() + 5), min(canvas.height, ys.max() + 5)))
    label = R.canonical(text); new_w = int(round(R.DENSITY * len(label)))
    if new_w > R.MAX_W or new_w < 16: return None
    line = line.resize((new_w, R.H), Image.LANCZOS)
    b = io.BytesIO(); line.save(b, "PNG")
    return b.getvalue(), label, who


def _job(args):
    global _FULL
    i, text, who, seed = args
    if _FULL is None: _FULL = dict(R.fonts())
    R._F.clear(); R._F[who] = _FULL[who]                 # render_line picks its writer from fonts(): leave exactly one
    return (render_line_noaug if NOAUG else R.render_line)(text, seed * 1_000_003 + i)


def block_texts(corpus, k):
    f = sorted(glob.glob(os.path.join(SRC.format(slug=FONTS[k], corpus=corpus), "train-*.parquet")))
    out, pos = [], 0
    for fp in f:
        pf = pq.ParquetFile(fp)
        for g in range(pf.metadata.num_row_groups):
            m = pf.metadata.row_group(g).num_rows
            if pos + m > k * PER and pos < (k + 1) * PER:
                t = pf.read_row_group(g, columns=["text"]).column("text").to_pylist()
                out += t[max(0, k * PER - pos): (k + 1) * PER - pos]
            pos += m
    assert len(out) == PER, (k, len(out))
    return out


def reserve_pool(corpus, used, seed):
    ok = R.covered_chars(); pool = []
    for raw in open(os.path.join(FILES, BIG[corpus]), encoding="utf-8"):
        t = raw.strip()
        if t and t not in used and set(R.to_glyphs(t)) <= ok: pool.append(t)
    random.Random(seed).shuffle(pool)
    assert len(pool) >= RESERVE * len(WHO), len(pool)
    return pool[:RESERVE * len(WHO)]


def main(a):
    global OUT, NOAUG
    if a.noaug:
        NOAUG, OUT = True, OUT.replace("heb_human10uni_", "heb_human10uninoaug_")
    from datasets import Dataset, Features, Image as HfImage, Value
    feats = Features({"image": HfImage(), "text": Value("string"), "style": Value("string")})
    for corpus in (["byp", "llmgen"] if a.corpus == "both" else [a.corpus]):
        texts = [block_texts(corpus, k) for k in range(10)]
        used = {t for b in texts for t in b}
        ok = R.covered_chars(); bad = sum(1 for t in used if not set(R.to_glyphs(t)) <= ok)
        print(f"[{corpus}] 10 blocks x {PER} lines | lines with a glyph the handwriting fonts lack: {bad}", flush=True)
        reserve = reserve_pool(corpus, used, a.seed)
        out = OUT.format(corpus=corpus); os.makedirs(out, exist_ok=True)
        if a.preview:
            sheet_rows = []
            for p in range(10):
                r = _job((p, texts[p][0], WHO[p], a.seed))
                if r: sheet_rows.append((Image.open(io.BytesIO(r[0])), r))
            Wd = max(im.width for im, _ in sheet_rows); sheet = Image.new("L", (Wd, 76 * len(sheet_rows)), 255)
            for k, (im, r) in enumerate(sheet_rows): sheet.paste(im, (Wd - im.width, 76 * k)); print(k, r[2], r[1])
            sheet.save(os.path.join(out, "preview.png")); print("->", os.path.join(out, "preview.png")); continue
        skipped = [0] * 10; rptr = [0] * 10
        with Pool(a.procs) as pool:
            for j in range(SHARDS):
                shard_path = os.path.join(out, f"train-{j:05d}-of-{SHARDS:05d}.parquet")
                if a.resume and os.path.exists(shard_path):          # finished shard of an interrupted run (only valid while nothing was skipped: reserve untouched)
                    print(f"[{corpus}] shard {j + 1}/{SHARDS}: exists, skipped", flush=True); continue
                rows = []
                for p in range(10):
                    base = j * PS; want = PS; got = []
                    jobs = [(p * PER + base + t, texts[p][base + t], WHO[p], a.seed) for t in range(want)]
                    res = pool.map(_job, jobs, chunksize=50)
                    got = [r for r in res if r]; skipped[p] += want - len(got)
                    while len(got) < want:                               # top up from this participant's own reserve
                        need = want - len(got); lo = p * RESERVE + rptr[p]; take = reserve[lo: lo + need + 50]; rptr[p] += len(take)
                        assert take, f"reserve of participant {p + 1} exhausted"
                        r2 = pool.map(_job, [(10_000_000 + lo + t, s, WHO[p], a.seed) for t, s in enumerate(take)], chunksize=20)
                        got += [r for r in r2 if r][:need]
                    rows += got
                random.Random(a.seed + j).shuffle(rows)
                ds = Dataset.from_dict({"image": [{"bytes": b, "path": None} for b, _, _ in rows], "text": [t for _, t, _ in rows],
                                        "style": [w for _, _, w in rows]}, features=feats)
                ds.to_parquet(shard_path + ".tmp"); os.replace(shard_path + ".tmp", shard_path)
                print(f"[{corpus}] shard {j + 1}/{SHARDS}: {len(rows)} lines | skipped so far {sum(skipped)} (reserve used {sum(rptr)})", flush=True)
        json.dump({"corpus": corpus, "writers": WHO, "per_writer": PER, "rows": PER * 10, "seed": a.seed, "skipped_replaced_from_reserve": sum(skipped),
                   "renderer": ("render_line_noaug (per-character variant only, NO jitter)" if NOAUG else "exp36/render_hhf11_llm3.py render_line (per-character variant + jitter)"), "text": "paired with heb_webfonts10mix (writer p = font p block)"},
                  open(os.path.join(out, "render_meta.json"), "w"), indent=1)
        print("done", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="both", choices=["both", "byp", "llmgen"])
    p.add_argument("--seed", type=int, default=42); p.add_argument("--procs", type=int, default=12); p.add_argument("--preview", action="store_true"); p.add_argument("--resume", action="store_true")
    p.add_argument("--noaug", action="store_true", help="no jitter at all (see the docstring)")
    main(p.parse_args())
