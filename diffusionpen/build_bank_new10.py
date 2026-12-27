#!/usr/bin/env python3
"""Verified bigram bank for the 10 NEW styles (pt01..pt10) from the vanilla-start DiffusionPen finetune
(cyttic/diffusionpen-new10-vanilla, local copy test-diff-pen/new10_model/models/).

For every style and every unit (594 bigrams; --singles adds the 27 letters) generate --target (10) images.
Each image is read by the exp35 recognizer (cyttic/exp35-trocr-large-en-ctc-seqhead-allreal-synpunct, GREEDY CTC,
no LM, so the LM cannot "repair" a wrong picture; non-Hebrew characters in the reading are ignored). If the reading != the unit text the image is thrown away and
regenerated; after more than --max-fail (5) failed regenerations of one image the unit is NOT created for that style
(its already accepted images are dropped too, unless --keep-partial).

    python build_bank_new10.py --sanity          # exp35 vs the REAL renders (no generation)
    python build_bank_new10.py --smoke           # 4 units, 1 style
    python build_bank_new10.py                   # all 10 styles x 594 units x 10
Output: bank_new10/<style>/<idx>_<unit>/v0..v9.png (+ manifest.tsv, discarded.txt per style); resumable per unit.
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse, itertools, json, os, re, sys, time

import numpy as np, torch
from PIL import Image, ImageOps

TDP = DIFFUSIONPEN
HERE = os.path.dirname(os.path.abspath(__file__)); DS = os.path.join(HERE, "hebrew_bigrams_new10")
sys.path.insert(0, TDP)
import build_char_bank
from build_char_bank import build_args, load_model, to_pil
build_char_bank.STYLE_CLASSES = 339                     # the vanilla checkpoint keeps upstream's 339-way label head
CW, CH = 256, 64
BASE = "אבגדהוזחטיכלמנסעפצקרשת"; ALL27 = BASE + "ךםןףץ"
VERIFIER = "exp35-ctc-large-en"


def units(singles):
    return ["".join(p) for p in itertools.product(BASE, ALL27)] + (list(ALL27) if singles else [])


def letters(t):                                          # the GT is letters only: stray punctuation/digits the line model adds on tiny crops are ignored
    return re.sub(r"[^א-ת]", "", t)


def pad(im):
    im = im.convert("RGB"); w, h = im.size; im = im.resize((max(1, int(w * CH / h)), CH))
    return ImageOps.pad(im, (CW, CH), color=(255, 255, 255)) if im.width <= CW else im.resize((CW, CH))


def ink_crop(im, thr=200):
    a = np.asarray(im.convert("L")) < thr; c = np.where(a.any(0))[0]; r = np.where(a.any(1))[0]
    return im.crop((int(c[0]), int(r[0]), int(c[-1]) + 1, int(r[-1]) + 1)) if len(c) else im


def hcrop(im, thr=200):                                  # bank format: crop to the ink horizontally, keep the full height
    a = np.asarray(im.convert("L")) < thr; c = np.where(a.any(0))[0]
    return im.crop((int(c[0]), 0, int(c[-1]) + 1, im.height)) if len(c) else im


@torch.no_grad()
def read_greedy(images, bs=32):
    """exp35-large greedy CTC readings (no LM), one string per image; input = ink-cropped image."""
    import exp32_backend as eb
    model, chars, _ = eb._load(VERIFIER)
    out = []
    for s in range(0, len(images), bs):
        pre = [eb._preprocess(eb._to_rgb(ink_crop(im))) for im in images[s:s + bs]]
        px = torch.stack([p for p, _ in pre]).to(eb._device); cols = torch.tensor([c for _, c in pre])
        with torch.autocast("cuda", dtype=torch.float16, enabled=eb._device == "cuda"):
            lp = model(px, cols).float().cpu()
        for j in range(len(pre)):
            ids = lp[j, : int(cols[j]) * eb.SUB].argmax(-1).tolist(); prev, txt = 0, []
            for k in ids:
                if k != prev and k != 0: txt.append(chars[k])
                prev = k
            out.append("".join(txt).strip())
    return out


def sanity(a):
    """How often does exp35 read the REAL rendered units exactly? (upper bound for what a perfect generator can pass)"""
    import random
    rows = [l.rstrip("\n").split(",", 2) for l in open(f"{DS}/splits_words/heb_train_val.txt", encoding="utf-8")]
    random.seed(0); random.shuffle(rows); rows = rows[:600]
    ims = [Image.open(f"{DS}/words/{r[0]}").convert("RGB") for r in rows]
    rd = read_greedy(ims)
    for kind, sel in (("bigrams", [i for i, r in enumerate(rows) if len(r[2]) == 2]), ("single letters", [i for i, r in enumerate(rows) if len(r[2]) == 1])):
        ok = sum(rd[i] == rows[i][2] for i in sel); ok2 = sum(letters(rd[i]) == rows[i][2] for i in sel)
        print(f"real renders, exp35 greedy, {kind}: raw exact {ok}/{len(sel)} = {100 * ok / max(1, len(sel)):.1f}% | letters-only exact {ok2}/{len(sel)} = {100 * ok2 / max(1, len(sel)):.1f}%")
    bad = [(rows[i][2], rd[i]) for i in range(len(rows)) if rd[i] != rows[i][2]][:25]
    print("examples (GT -> read):", bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--styles", default="pt01,pt02,pt03,pt04,pt05,pt06,pt07,pt08,pt09,pt10")
    ap.add_argument("--target", type=int, default=10, help="images per unit")
    ap.add_argument("--max-fail", type=int, default=5, dest="max_fail", help="regenerations allowed per image; more failures -> unit not created")
    ap.add_argument("--keep-partial", action="store_true", dest="keep_partial")
    ap.add_argument("--singles", action="store_true", help="also the 27 single letters")
    ap.add_argument("--retry-discarded", action="store_true", dest="retry_discarded",
                    help="ONE pass over the units discarded earlier: generate --target images once, keep every accepted one (even a single image); no regeneration")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--model", default=f"{TDP}/new10_model")
    ap.add_argument("--out", default=os.path.join(HERE, "bank_new10"))
    ap.add_argument("--sanity", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.sanity:
        return sanity(a)

    styles = a.styles.split(",")[:1] if a.smoke else a.styles.split(",")
    wd = json.load(open(f"{DS}/writers_dict_train.json"))
    U = units(a.singles)[:4] if a.smoke else units(a.singles)
    print(f"=== {len(styles)} styles | {len(U)} units | {a.target} images each | verifier {VERIFIER} greedy | max {a.max_fail} regenerations ===", flush=True)
    args = build_args(type("A", (), {"steps": a.steps, "style": 0, "save_path": a.model,
        "style_path": f"{TDP}/style_models/iam_style_diffusionpen.pth",
        "stable_dif_path": f"{TDP}/stable-diffusion-v1-5", "device": a.device})())
    diffusion, ema, vae, ddim, fe, tok, te, transform = load_model(args, [int("".join(filter(str.isdigit, a.device)) or 0)])
    ddim.set_timesteps(a.steps)

    @torch.no_grad()
    def gen_n(u, n, label, wdir, files):
        simg = []
        for _ in range(n):
            pick = np.random.choice(files, 5, replace=False)
            simg += [transform(pad(Image.open(f"{wdir}/{f}"))) for f in pick]
        simgs = torch.stack(simg).to(a.device); sfeat = fe(simgs).to(a.device)
        tf = tok([u] * n, padding="max_length", truncation=True, return_tensors="pt", max_length=40).to(a.device)
        lbl = torch.tensor([label] * n).long().to(a.device)
        x = torch.randn((n, 4, CH // 8, CW // 8)).to(a.device)
        for t in ddim.timesteps:
            tt = (torch.ones(n) * int(t)).long().to(a.device)
            x = ddim.step(ema(x, tt, tf, lbl, original_images=simgs, mix_rate=None, style_extractor=sfeat), t, x).prev_sample
        img = (vae.module.decode((1 / 0.18215 * x).to(torch.float32)).sample / 2 + 0.5).clamp(0, 1)
        return [to_pil(img[i].cpu()) for i in range(n)]

    for si, style in enumerate(styles):
        label = wd[style]; wdir = f"{DS}/words/{style}"
        files = [f for f in os.listdir(wdir) if f.endswith(".png")]
        out = os.path.join(a.out, style); os.makedirs(out, exist_ok=True)
        t0 = time.time(); manifest, discarded, n_gen = [], [], 0
        dpath = os.path.join(out, "discarded.txt")
        prev_disc = set(open(dpath, encoding="utf-8").read().split()) if os.path.exists(dpath) else set()   # discarded in an earlier run: do not retry
        print(f"\n##### {style} ({si + 1}/{len(styles)}), label {label} #####", flush=True)
        for ui, u in enumerate(U):
            d = os.path.join(out, f"{ui:04d}_{u}")
            if os.path.isdir(d) and len(os.listdir(d)) >= 1:                # resume: a unit with images is done (also partial units from --retry-discarded)
                manifest.append(f"{ui:04d}\t{u}\t{len(os.listdir(d))}\t(resumed)"); continue
            if a.retry_discarded:
                if u not in prev_disc:
                    continue
                ims = gen_n(u, a.target, label, wdir, files); n_gen += a.target; rd = read_greedy(ims)
                ok = [im for im, r in zip(ims, rd) if letters(r) == u]
                if ok:
                    os.makedirs(d, exist_ok=True)
                    for k, im in enumerate(ok): hcrop(im).save(os.path.join(d, f"v{k}.png"))
                    manifest.append(f"{ui:04d}\t{u}\t{len(ok)}\t1 pass (partial)")
                else:
                    discarded.append(u); manifest.append(f"{ui:04d}\t{u}\t0\tDISCARDED (0 of {a.target} accepted in one pass)")
                continue
            if u in prev_disc:
                discarded.append(u); manifest.append(f"{ui:04d}\t{u}\t0\tDISCARDED (earlier run)"); continue
            acc = [None] * a.target; fails = 0; todo = list(range(a.target)); rounds = 0
            while todo and rounds <= a.max_fail:                              # round 0 = first try, rounds 1..max_fail = regenerations
                ims = gen_n(u, len(todo), label, wdir, files); n_gen += len(todo)
                rd = read_greedy(ims); nxt = []
                for slot, im, r in zip(todo, ims, rd):
                    if letters(r) == u: acc[slot] = im
                    else: nxt.append(slot)
                todo = nxt; rounds += 1
            fails = len(todo)
            ok = [im for im in acc if im is not None]
            if fails == 0 or (a.keep_partial and ok):
                os.makedirs(d, exist_ok=True)
                for k, im in enumerate(ok): hcrop(im).save(os.path.join(d, f"v{k}.png"))
                manifest.append(f"{ui:04d}\t{u}\t{len(ok)}\t{rounds}")
            else:
                discarded.append(u); manifest.append(f"{ui:04d}\t{u}\t0\tDISCARDED ({fails} of {a.target} images failed {a.max_fail + 1} tries)")
            if ui % 10 == 0 or a.smoke:
                el = time.time() - t0; print(f"  {style} [{ui + 1}/{len(U)}] discarded {len(discarded)} | {el / 60:.0f}m, ~{el / (ui + 1) * (len(U) - ui - 1) / 60:.0f}m left", flush=True)
        open(os.path.join(out, "manifest.tsv"), "w", encoding="utf-8").write("\n".join(manifest) + "\n")
        open(os.path.join(out, "discarded.txt"), "w", encoding="utf-8").write("\n".join(discarded) + "\n")
        print(f"== {style} DONE: {len(U) - len(discarded)}/{len(U)} units created, {len(discarded)} discarded, {n_gen} generations, {(time.time() - t0) / 60:.0f}m ==", flush=True)
    print("ALL DONE ->", a.out)


if __name__ == "__main__":
    main()
