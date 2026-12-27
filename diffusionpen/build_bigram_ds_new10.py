#!/usr/bin/env python3
"""DiffusionPen finetune dataset for the NEW handwriting fonts (letter-scan-extractor): every Hebrew bigram + single letter, letters only.

Source: $FONTS_ROOT/participants/participant_NN{,_r2,_r3}.ttf -- one participant = one writer = one STYLE; the
three TTFs are the three repetitions (variants) of every letter the participant wrote on the form. Each unit is rendered with EVERY LETTER drawn
at random from that participant's three variants (so a style covers the writer's natural variation), RTL, on one shared baseline.

Units per participant: 594 bigrams (22 base-letter firsts x 27 seconds, finals only as second letter; letters drawn at random from the 3 variants)
+ 81 single-letter images = EVERY one of the 27 letters rendered once in EACH of the participant's 3 variants (pure repetition 1, 2, 3, not mixed)
= 675 per participant. NO digits, NO punctuation. 10 participants x 675 = 6,750 images.

Layout = build_bigram_ds.py (so the existing DiffusionPen finetune / sampling code plugs in): 256x64 RGB white page, black ink, ink centred, a typical
letter ~22 px tall (EM = 40 px), baseline at y = 38.

Output (--out, default hebrew_bigrams_new10/):
    saved/train_word_HEB.pt, saved/test_word_HEB.pt     list[(PIL 256x64 RGB, transcript, writer_slot, relpath)]
    words/<writer>/<unit_idx>_0.png                      writer = pt01..pt10
    splits_words/heb_train_val.txt / heb_test.txt        "relpath,writer_str,word"
    writers_dict_train.json / writers_dict_test.json     pt01..pt10 -> style slot 0..9 (--slot-start; ONLY these 10 styles exist in this set)
    letter2index.json / index2letter.json / character_classes.json (copied)
    variants_used.tsv                                    which variant (1-3) each letter of each image came from
    stats.json, preview/*.png

    python build_bigram_ds_new10.py
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse, itertools, json, os, random, shutil

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS_DIR = (FONTS_ROOT + "/participants")
SRC_HEBREW = os.path.join(REPO, "diffusionpen", "hebrew")
BASE = "אבגדהוזחטיכלמנסעפצקרשת"
FINALS = "ךםןףץ"
ALL27 = BASE + FINALS
W, H = 256, 64
EM_PX = 40            # typical letter ~22 px tall (BODY = 0.56 em), as in the existing 17-font dataset
BASELINE = 38         # px from the top
SS = 4                # supersampling: draw at 4x, downsample with LANCZOS


def units():
    """(text, forced_variant): 594 bigrams (variant mixed per letter -> None) + 3 x 27 single letters (variant 0, 1, 2 = repetition 1, 2, 3)."""
    bigrams = [("".join(p), None) for p in itertools.product(BASE, ALL27)]                   # 594
    singles = [(ch, v) for v in range(3) for ch in ALL27]                                     # 81
    return bigrams + singles


def render_unit(text, fonts3, rng, forced=None):
    """text in logical order (first letter = rightmost). fonts3 = the participant's three ImageFonts (variant 1..3).
    Returns (PIL 256x64 RGB, [variant per letter])."""
    picks = [int(rng.integers(0, 3)) if forced is None else int(forced) for _ in text]
    advs = [fonts3[v].getlength(ch) for ch, v in zip(text, picks)]
    x_right = sum(advs)                                   # RTL: first letter on the right
    layer = Image.new("L", (int(sum(advs)) + 400, H * SS), 255)
    d = ImageDraw.Draw(layer)
    x = 200 + x_right
    for ch, v, adv in zip(text, picks, advs):
        x -= adv
        d.text((x, BASELINE * SS), ch, font=fonts3[v], fill=0, anchor="ls")
    a = np.asarray(layer) < 160
    cols = np.where(a.any(axis=0))[0]
    if len(cols) == 0:
        raise RuntimeError(f"empty render for {text!r}")
    cx = (cols.min() + cols.max()) / 2.0
    page = Image.new("L", (W * SS, H * SS), 255)
    page.paste(layer, (int(round(W * SS / 2 - cx)), 0))
    return page.resize((W, H), Image.LANCZOS).convert("RGB"), [v + 1 for v in picks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "hebrew_bigrams_new10"))
    ap.add_argument("--participants", default="1-10", help="e.g. 1-10 or 1,2,5")
    ap.add_argument("--slot-start", type=int, default=0, dest="slot_start", help="first style slot (0: this set has only the 10 new styles)")
    ap.add_argument("--test-frac", type=float, default=0.04, dest="test_frac")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    if "-" in args.participants:
        a, b = args.participants.split("-"); parts = list(range(int(a), int(b) + 1))
    else:
        parts = [int(x) for x in args.participants.split(",")]
    writers = [f"pt{p:02d}" for p in parts]
    U = units()
    print(f"{len(U)} units x {len(parts)} participants = {len(U) * len(parts):,} images -> {args.out}")
    for d in ("saved", "splits_words", "preview"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)

    rows, var_log = [], ["writer\tunit_idx\ttext\tvariant_per_letter"]
    for wi, (p, wr) in enumerate(zip(parts, writers)):
        fonts3 = [ImageFont.truetype(os.path.join(FONTS_DIR, f"participant_{p:02d}{suf}.ttf"), EM_PX * SS) for suf in ("", "_r2", "_r3")]
        wdir = os.path.join(args.out, "words", wr); os.makedirs(wdir, exist_ok=True)
        for ui, (text, forced) in enumerate(U):
            rng = np.random.default_rng(args.seed * 1_000_003 + p * 10_007 + ui)
            img, picks = render_unit(text, fonts3, rng, forced)
            name = f"{ui:04d}_0.png"
            img.save(os.path.join(wdir, name))
            rows.append((img, text, args.slot_start + wi, f"{wr}/{name}"))
            var_log.append(f"{wr}\t{ui}\t{text}\t{''.join(map(str, picks))}")
        print(f"  [{wi + 1}/{len(parts)}] {wr} (participant {p:02d}): done ({len(rows):,} total)", flush=True)

    # ---- previews: one row per participant, a fixed set of units; and the same bigram under different random variant draws ----
    show = ["אב", "בנ", "די", "חל", "לד", "פק", "לם", "תף", "ש", "ק"]
    sheet = Image.new("RGB", (W * len(show), H * len(parts)), "white")
    by = {}
    for r in rows:
        by.setdefault((r[3].split("/")[0], r[1]), r[0])                      # first image of each (writer, text)
    for ri, wr in enumerate(writers):
        for ci, t in enumerate(show):
            sheet.paste(by[(wr, t)], (ci * W, ri * H))
    sheet.save(os.path.join(args.out, "preview", "sheet_all_participants.png"))
    p0 = parts[0]
    fonts3 = [ImageFont.truetype(os.path.join(FONTS_DIR, f"participant_{p0:02d}{suf}.ttf"), EM_PX * SS) for suf in ("", "_r2", "_r3")]
    demo = Image.new("RGB", (W * 4, H * 6), "white")
    for k, t in enumerate(["לד", "בנ", "תם", "שמ", "קי", "הוא"[:2]]):
        for j in range(4):
            demo.paste(render_unit(t, fonts3, np.random.default_rng(1000 * k + j))[0], (j * W, k * H))
    demo.save(os.path.join(args.out, "preview", f"variants_demo_pt{p0:02d}.png"))

    random.shuffle(rows)
    n_test = int(len(rows) * args.test_frac)
    test, train = rows[:n_test], rows[n_test:]
    torch.save(train, os.path.join(args.out, "saved", "train_word_HEB.pt"))
    torch.save(test, os.path.join(args.out, "saved", "test_word_HEB.pt"))
    for split, chunk in (("heb_train_val", train), ("heb_test", test)):
        with open(os.path.join(args.out, "splits_words", f"{split}.txt"), "w", encoding="utf-8") as f:
            for _, word, slot, rel in chunk:
                f.write(f"{rel},{writers[slot - args.slot_start]},{word}\n")
    wd = {w: args.slot_start + i for i, w in enumerate(writers)}
    for nm in ("writers_dict_train.json", "writers_dict_test.json"):
        json.dump(wd, open(os.path.join(args.out, nm), "w"), ensure_ascii=False, indent=1)
    for nm in ("letter2index.json", "index2letter.json", "character_classes.json"):
        src = os.path.join(SRC_HEBREW, nm)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.out, nm))
    open(os.path.join(args.out, "variants_used.tsv"), "w", encoding="utf-8").write("\n".join(var_log) + "\n")
    json.dump({"units": len(U), "bigrams": 594, "single_letter_images": 81, "single_letters_per_variant": 27, "participants": parts, "writers": writers, "slots": wd, "variants": 1, "train": len(train), "test": len(test),
               "letters_only": True, "variant_mixing": "bigrams: each letter drawn at random from the participant's 3 variants; single letters: each of the 27 letters once per variant",
               "em_px": EM_PX, "baseline_px": BASELINE}, open(os.path.join(args.out, "stats.json"), "w"), ensure_ascii=False, indent=1)
    print(f"DONE: train {len(train):,} / test {len(test):,} -> {args.out}")


if __name__ == "__main__":
    main()
