# -*- coding: utf-8 -*-
"""
Patch the 10 WebFonts so every character of the BYP / LLMGen 250k corpora has a glyph.

Coverage gaps in experiment-hebrew-fonts/flat (checked against both corpora's 49 chars):
    AnkaCLM-Bold    ׳ ״
    Nachlaot        . ׳ ״
    Refoyl          / ׳ ״
Without a glyph the renderer draws .notdef (a box) while the label keeps the real char.

Fixes, preferring each font's own glyphs so the style stays intact:
    ׳ (U+05F3)  -> the font's own ' glyph (cmap alias)
    ״ (U+05F4)  -> the font's own " glyph (cmap alias)
    Nachlaot .  -> a new glyph: its own middle dot (U+00B7) moved down onto the baseline
    Refoyl /    -> slash copied from AnkaCLM-Bold (bold, upright), scaled to Refoyl's em
The other 7 fonts are copied unchanged. Output keeps the original filenames, so the
`style` column of the rendered datasets names the original font.

    python patch_webfonts10.py
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse
import math
import os
import shutil

from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

SRC = (FONTS_ROOT + "/webfonts/flat")
OUT = (FONTS_ROOT + "/webfonts/flat10_patched")
SLASH_DONOR = "AnkaCLM-Bold.ttf"
CORPORA = [(FILES + "/sentences_byp_punct_250k_lenmatched.txt"),
           (FILES + "/sentences_llm3_250k.txt")]


def set_cmap(font, cp, glyph_name):
    for t in font["cmap"].tables:
        if t.isUnicode():
            t.cmap[cp] = glyph_name


def add_glyph(font, name, draw, advance, lsb_from_glyph=True):
    """Add a TrueType glyph drawn by `draw(pen)`."""
    pen = TTGlyphPen(font.getGlyphSet())
    draw(pen)
    g = pen.glyph()
    order = font.getGlyphOrder() + [name]
    font.setGlyphOrder(order)
    font["glyf"][name] = g
    g.recalcBounds(font["glyf"])
    font["hmtx"][name] = (advance, getattr(g, "xMin", 0))
    font["maxp"].numGlyphs = len(order)
    if "post" in font and hasattr(font["post"], "extraNames"):
        pass  # post format 2 names are rebuilt from glyph order on save


def alias_geresh(font):
    cm = font.getBestCmap()
    for heb, asc in ((0x05F3, "'"), (0x05F4, '"')):
        if heb not in cm:
            assert ord(asc) in cm, f"no {asc!r} to alias"
            set_cmap(font, heb, cm[ord(asc)])


def patch_nachlaot_period(font):
    """Nachlaot's U+00B7 is an empty (space) glyph, so there is no in-font dot to reuse.
    Draw a round dot as wide as its own comma's stroke, on the baseline, with the comma's
    advance -- the period and comma of a handwriting font share the pen and the spacing."""
    cm = font.getBestCmap()
    if ord(".") in cm:
        return
    comma = cm[ord(",")]
    g = font["glyf"][comma]
    g.recalcBounds(font["glyf"])
    r = (g.xMax - g.xMin) / 2
    cx, cy = g.xMin + r, r


    def draw(pen):
        pts = []
        for i in range(8):

            a0 = math.radians(45 * i)
            am = math.radians(45 * i + 22.5)
            pts.append(((cx + r * math.cos(a0), cy + r * math.sin(a0)),
                        (cx + (r / math.cos(math.radians(22.5))) * math.cos(am),
                         cy + (r / math.cos(math.radians(22.5))) * math.sin(am))))
        pen.moveTo(pts[0][0])
        for i in range(8):
            pen.qCurveTo(pts[i][1], pts[(i + 1) % 8][0])
        pen.closePath()

    add_glyph(font, "period", draw, font["hmtx"][comma][0])
    set_cmap(font, ord("."), "period")


def patch_refoyl_slash(font, donor_path):
    if ord("/") in font.getBestCmap():
        return
    donor = TTFont(donor_path)
    dname = donor.getBestCmap()[ord("/")]
    s = font["head"].unitsPerEm / donor["head"].unitsPerEm
    dgs = donor.getGlyphSet()
    adv = int(round(donor["hmtx"][dname][0] * s))
    add_glyph(font, "slash", lambda pen: dgs[dname].draw(TransformPen(pen, (s, 0, 0, s, 0, 0))), adv)
    set_cmap(font, ord("/"), "slash")


def main(a):
    os.makedirs(a.out, exist_ok=True)
    chars = set()
    for c in CORPORA:
        with open(c, encoding="utf-8") as f:
            for line in f:
                chars |= set(line.strip())
    chars.discard(" ")

    for fn in sorted(os.listdir(a.src)):
        if not fn.lower().endswith((".ttf", ".otf")):
            continue
        src = os.path.realpath(os.path.join(a.src, fn))
        dst = os.path.join(a.out, fn)
        font = TTFont(src)
        missing = [c for c in chars if ord(c) not in font.getBestCmap()]
        if not missing:
            shutil.copyfile(src, dst)
            print(f"{fn:40s} copied")
            continue
        alias_geresh(font)
        if fn == "Nachlaot.ttf":
            patch_nachlaot_period(font)
        if fn == "Refoyl.ttf":
            patch_refoyl_slash(font, os.path.join(a.src, SLASH_DONOR))
        font.save(dst)
        still = [c for c in chars if ord(c) not in TTFont(dst).getBestCmap()]
        assert not still, f"{fn} still missing {still}"
        print(f"{fn:40s} patched {''.join(sorted(missing))}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=SRC)
    p.add_argument("--out", default=OUT)
    main(p.parse_args())
