# -*- coding: utf-8 -*-
"""
Single-font WebFonts datasets: each of the 10 web fonts x each 250k corpus (BYP, LLMGen)
= 20 datasets, one font per dataset.

Rendering matches diffpen-hebrew2/render_webfonts_corpus.py (the WebFonts ladder): 48pt
nominal, 6px pad, whole line normalized to 64px height, lines wider than 2304px (the
HebrewBlockProcessor budget) rejected, no augmentation. Two deliberate differences:

  * text is rendered VERBATIM -- punctuation and digits included (the ladder stripped to
    Hebrew letters). Both corpora were built to keep punctuation. Fonts with coverage
    gaps are patched first by patch_webfonts10.py; this script asserts full coverage.
  * PAIRED across fonts: every font of a corpus gets the same lines in the same row order
    (seed-42 shuffle), so per-font datasets differ only in the font. The corpora are the
    *_fit.txt versions from fit_corpus_width.py, where every line too wide in some font was
    already replaced by a same-word-count line that fits -- so all 250,000 lines render. The
    drop-from-all-10 filter below is kept only as a safety net and should drop nothing.

Output (per dataset): <out-root>/heb_webfont_<slug>_<corpus>/train-0000i-of-0000N.parquet
with columns {image, text, style} -- the ladder's schema; `style` = original font name.

    python render_webfonts10.py            # all 20
    python render_webfonts10.py --corpus byp --fonts nachlaot --n 200 --out-root /tmp/x
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse
import io
import json
import math
import os
import random
from multiprocessing import Pool

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

FONTS_DIR = (FONTS_ROOT + "/webfonts/flat10_patched")
CORPORA = {
    "byp": (FILES + "/sentences_byp_punct_250k_lenmatched_fit.txt"),
    "llmgen": (FILES + "/sentences_llm3_250k_fit.txt"),
}
FONTS = {  # slug -> file (paper Table order, Dana Yad 10th)
    "anka": "AnkaCLM-Bold.ttf",
    "ellinia": "ElliniaCLM-LightItalic.otf",
    "ktavyad-medium": "KtavYadCLM-MediumItalic.ttf",
    "ktavyad-bold": "KtavYadCLM-BoldItalic.ttf",
    "gveretlevin": "GveretLevinAlefAlefAlef-Regular.otf",
    "nachlaot": "Nachlaot.ttf",
    "refoyl": "Refoyl.ttf",
    "solitreo": "Solitreo-Regular.ttf",
    "playpen": "PlaypenSansHebrew[wght].ttf",
    "danayad": "DanaYadAlefAlefAlef-Normal.otf",
}
H, MAX_W, SIZE, PAD = 64, 2304, 48, 6

_font = None


def _init(path):
    global _font
    _font = ImageFont.truetype(path, SIZE)


def _bbox(text):
    return ImageDraw.Draw(Image.new("L", (10, 10))).textbbox((0, 0), text, font=_font, direction="rtl")


def measure(text):
    """Final width at 64px height, or None if the line renders empty."""
    bb = _bbox(text)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    if w <= 0 or h <= 0:
        return None
    return int(round((w + 2 * PAD) * H / (h + 2 * PAD)))


def render(text):
    bb = _bbox(text)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    im = Image.new("L", (w + 2 * PAD, h + 2 * PAD), 255)
    ImageDraw.Draw(im).text((PAD - bb[0], PAD - bb[1]), text, font=_font, fill=0, direction="rtl")
    im = im.resize((max(1, int(round(im.width * H / im.height))), H), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def load_lines(path, n, seed):
    with open(path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    random.Random(seed).shuffle(lines)
    return lines[:n] if n else lines


def check_coverage(lines, font_paths):
    chars = {c for l in lines for c in l} - {" "}
    for p in font_paths:
        cm = TTFont(p, fontNumber=0).getBestCmap()
        miss = sorted(c for c in chars if ord(c) not in cm)
        assert not miss, f"{os.path.basename(p)} has no glyph for {''.join(miss)} -- run patch_webfonts10.py"


def render_shards(pool, lines, style, out_dir, shard):
    """Render and write one shard at a time -- holding a whole dataset's PNGs in the
    parent (~4 GB + pickling copies) got the process OOM-killed next to an upload."""
    from datasets import Dataset, Features, Image as HfImage, Value
    feats = Features({"image": HfImage(), "text": Value("string"), "style": Value("string")})
    os.makedirs(out_dir, exist_ok=True)
    k = math.ceil(len(lines) / shard)
    for i in range(k):
        part = lines[i * shard:(i + 1) * shard]
        imgs = pool.map(render, part, chunksize=500)
        Dataset.from_dict({"image": [{"bytes": b, "path": None} for b in imgs],
                           "text": part, "style": [style] * len(part)},
                          features=feats).to_parquet(os.path.join(out_dir, f"train-{i:05d}-of-{k:05d}.parquet"))
        del imgs


def main(a):
    slugs = a.fonts.split(",") if a.fonts else list(FONTS)
    all_paths = [os.path.join(a.fonts_dir, FONTS[s]) for s in FONTS]
    for corpus in (a.corpus.split(",") if a.corpus else list(CORPORA)):
        lines = load_lines(CORPORA[corpus], a.n, a.seed)
        check_coverage(lines, all_paths)
        print(f"[{corpus}] {len(lines):,} lines; measuring widths in all 10 fonts", flush=True)

        # pass 1 -- paired filter over ALL 10 fonts, even when rendering a subset
        drop = {}
        for s in FONTS:
            with Pool(a.procs, initializer=_init, initargs=(os.path.join(a.fonts_dir, FONTS[s]),)) as pool:
                ws = pool.map(measure, lines, chunksize=500)
            bad = [i for i, w in enumerate(ws) if w is None or w > MAX_W]
            for i in bad:
                drop.setdefault(i, []).append(s)
            print(f"  {s:15s} too wide/empty: {len(bad):,}  (max width {max(w or 0 for w in ws)})", flush=True)
        kept = [l for i, l in enumerate(lines) if i not in drop]
        print(f"  dropped {len(drop):,} lines (union over fonts) -> {len(kept):,} kept", flush=True)

        for s in slugs:
            out_dir = os.path.join(a.out_root, f"heb_webfont_{s}_{corpus}")
            path = os.path.join(a.fonts_dir, FONTS[s])
            style = os.path.splitext(FONTS[s])[0]
            with Pool(a.procs, initializer=_init, initargs=(path,)) as pool:
                render_shards(pool, kept, style, out_dir, a.shard)
            meta = {"font_slug": s, "font_file": FONTS[s], "style": style, "corpus": corpus,
                    "corpus_file": CORPORA[corpus], "rows": len(kept), "source_lines": len(lines),
                    "dropped_too_wide_any_font": len(drop), "seed": a.seed,
                    "height": H, "max_width": MAX_W, "nominal_pt": SIZE, "pad": PAD}
            with open(os.path.join(out_dir, "render_meta.json"), "w") as f:
                json.dump(meta, f, indent=1)
            print(f"  wrote {out_dir} ({len(kept):,} rows)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="", help="byp,llmgen (default both)")
    p.add_argument("--fonts", default="", help="comma-separated slugs (default all 10)")
    p.add_argument("--fonts-dir", default=FONTS_DIR)
    p.add_argument("--out-root", default=DATA)
    p.add_argument("--n", type=int, default=0, help="first N lines after shuffle (0 = all)")
    p.add_argument("--shard", type=int, default=50000)
    p.add_argument("--procs", type=int, default=14)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
