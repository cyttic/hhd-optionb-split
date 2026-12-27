# -*- coding: utf-8 -*-
"""Fit an existing line-image dataset to HHD GEOMETRY (post-processing; same text, same rows, same shard layout).

Generalises render_human10uni_hhdgeom.py (the 10k test: HHD test CER 40.05 -> 20.11) to any of the six exp39 250k sets. Per line, ONE random
real HHD TRAIN line is sampled from hhd_train_geometry.json (band height, band centre, px per non-space character, stroke width; measured at
64 px on 3,000 HHD lines drawn before the final split; 522 of them come from 98 writers of the current test set, see evaluation/geometry_leak_check.py) and the image is reshaped to it:
  1. letter-body band = rows with ink > 50% of the densest row;
  2. crop blank rows (never ink), then pad top/bottom with white so band / height = sampled band and the band centre = sampled centre (padding only, ink is never cropped);
  3. resize to 64 px high x (sampled px/char x non-space characters) wide (resampled up to 10 times if > 2304 px, then clamped);
  0. (done FIRST, at the source resolution) stroke: measured stroke s (2 x median distance-transform value on the ink ridge) moved toward the
     sampled HHD stroke t divided by the coming resize factor: k = clip(round(t / f - s), -3, +3) px of stroke width, applied at 2x
     resolution so steps are 1 px (k > 0 dilation, k < 0 erosion, erosion never below a 1.5 px stroke); steps 1-3 are then measured on the stroke-adjusted image, so the band is exact.
     Unlike the 10k test (thickening only, fixed mix) this can also THIN, because some web fonts are bolder than HHD pens.
  Ink threshold everywhere = min(200, (min + median) / 2), the threshold used to measure HHD.

    python fit_hhd_geometry.py --sets all --preview      # 12 lines per set -> <dst>/preview.png + stats
    python fit_hhd_geometry.py --sets all
-> $DATA/heb_<set>_hhdgeom_<c>_250k/train-0000j-of-00010.parquet     (set = webfonts10mix | human10uni | human10bi)
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse, glob, io, json, os, random, zlib
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFilter
from scipy import ndimage

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = DATA
SETS = [f"{s}_{c}" for s in ("webfonts10mix", "human10uni", "human10bi") for c in ("byp", "llmgen")]
GEOM = json.load(open(HHD_GEOMETRY))["rows"]
H, MAX_W = 64, 2304
STROKE_SCALE = float(os.environ.get("STROKE_SCALE", "0.9"))   # target-stroke calibration: 0.9 = closest match to the HHD stroke histogram over all six sets (tested 0.8-1.1)


def ink_of(a):
    return a < min(200, (int(a.min()) + float(np.median(a))) / 2)


def band(a):
    prof = ink_of(a).sum(1)
    if prof.max() == 0: return None
    core = np.where(prof > 0.5 * prof.max())[0]
    return core[0], core[-1] + 1


def stroke(a):
    ink = ink_of(a)
    if not ink.any(): return None
    dt = ndimage.distance_transform_edt(ink)
    return float(2 * np.median(dt[(dt >= ndimage.maximum_filter(dt, 3)) & ink]))


def geometry(a, g, n):
    """target canvas height, top offset and width for source array a and HHD sample g"""
    b0, b1 = band(a)
    W = min(max(int(round(g["pxchar"] * n)), 16), MAX_W)
    Ht = max(a.shape[0], int(round((b1 - b0) / g["band"])))
    top = min(max(0, int(round(g["center"] * Ht - (b0 + b1) / 2))), Ht - a.shape[0])
    return Ht, top, W


def fit(png, text, rng):
    """-> (png bytes, stroke change k) or (original png, None) when the line has no ink."""
    im = Image.open(io.BytesIO(png)).convert("L"); a = np.asarray(im)
    s = stroke(a)
    if band(a) is None or s is None: return png, None
    rows = np.where(ink_of(a).any(1))[0]                                      # crop blank rows (never ink): lets a line with wide margins grow
    im = im.crop((0, max(0, rows[0] - 1), im.width, min(im.height, rows[-1] + 2))); a = np.asarray(im)
    n = max(1, len(text.replace(" ", "")))
    for _ in range(10):
        g = GEOM[rng.randrange(len(GEOM))]
        if 16 <= g["pxchar"] * n <= MAX_W: break
    Ht, top, W = geometry(a, g, n)
    f = float(np.sqrt((H / Ht) * (W / im.width)))                            # ~ how much a stroke shrinks/grows in the final resize
    k = int(np.clip(round(STROKE_SCALE * g["stroke"] / f - s), -3, 3))                       # stroke width change in source px (done at 2x: 1 px steps)
    while k < 0 and s + k < 1.5: k += 1
    if k:
        big = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
        big = big.filter(ImageFilter.MinFilter(2 * k + 1) if k > 0 else ImageFilter.MaxFilter(2 * -k + 1))
        im = big.resize(im.size, Image.LANCZOS); a = np.asarray(im)
        if band(a) is None: return png, None
        Ht, top, W = geometry(a, g, n)                                         # re-measure the band on the stroke-adjusted image
    canvas = Image.new("L", (im.width, Ht), 255); canvas.paste(im, (0, top))
    out = canvas.resize((W, H), Image.LANCZOS)
    buf = io.BytesIO(); out.save(buf, "PNG")
    return buf.getvalue(), k


def _job(args):
    key, j, i, png, text, seed = args
    return fit(png, text, random.Random(zlib.crc32(f"{seed}:{key}:{j}:{i}".encode())))


def src_dst(key):
    s, c = key.rsplit("_", 1)
    return os.path.join(DS, f"heb_{s}_{c}_250k"), os.path.join(DS, f"heb_{s}_hhdgeom_{c}_250k")


def measure(pngs):
    st = {"band": [], "pxchar": [], "stroke": []}
    for png, text in pngs:
        a = np.asarray(Image.open(io.BytesIO(png)).convert("L"))
        b = band(a); s = stroke(a)
        if b is None or s is None: continue
        st["band"].append((b[1] - b[0]) / a.shape[0]); st["pxchar"].append(a.shape[1] * H / a.shape[0] / max(1, len(text.replace(" ", "")))); st["stroke"].append(s)
    return " | ".join(f"{k} {np.median(v):.3f} [{np.percentile(v, 10):.2f},{np.percentile(v, 90):.2f}]" for k, v in st.items())


def main(a):
    from datasets import Dataset, Features, Image as HfImage, Value
    feats = Features({"image": HfImage(), "text": Value("string"), "style": Value("string")})
    keys = SETS if a.sets == "all" else a.sets.split(",")
    print("HHD train target : band 0.359 [0.27,0.47] | pxchar 25.76 [19.2,35.0] | stroke 2.83 [2.0,4.0]", flush=True)
    with Pool(a.procs) as pool:
        for key in keys:
            src, dst = src_dst(key); os.makedirs(dst, exist_ok=True)
            shards = sorted(glob.glob(os.path.join(src, "train-*.parquet"))); assert len(shards) == 10, (src, len(shards))
            ks = {}
            for j, sp in enumerate(shards):
                out_p = os.path.join(dst, os.path.basename(sp))
                if a.resume and os.path.exists(out_p) and not a.preview: print(f"[{key}] {os.path.basename(sp)} exists, skipped", flush=True); continue
                t = pq.read_table(sp).to_pylist()
                if a.preview: t = t[:a.preview]
                res = pool.map(_job, [(key, j, i, r["image"]["bytes"], r["text"], a.seed) for i, r in enumerate(t)], chunksize=64)
                for _, k in res: ks[k] = ks.get(k, 0) + 1
                if a.preview:
                    print(f"[{key}] before: {measure([(r['image']['bytes'], r['text']) for r in t])}")
                    print(f"[{key}] after : {measure([(p, r['text']) for (p, _), r in zip(res, t)])}  | stroke change k: {dict(sorted(ks.items(), key=str))}", flush=True)
                    ims = [Image.open(io.BytesIO(p)) for p, _ in res[:12]]
                    Wd = max(im.width for im in ims); sheet = Image.new("L", (Wd, 70 * len(ims)), 255)
                    for q, im in enumerate(ims): sheet.paste(im, (Wd - im.width, 70 * q))
                    sheet.save(os.path.join(dst, "preview.png")); break
                ds = Dataset.from_dict({"image": [{"bytes": p, "path": None} for p, _ in res], "text": [r["text"] for r in t], "style": [r["style"] for r in t]},
                                       features=feats)
                ds.to_parquet(out_p + ".tmp"); os.replace(out_p + ".tmp", out_p)
                print(f"[{key}] shard {j + 1}/10: {len(t)} lines | stroke change k so far {dict(sorted(ks.items(), key=str))}", flush=True)
            if a.preview: continue
            meta = json.load(open(os.path.join(src, "render_meta.json"))) if os.path.exists(os.path.join(src, "render_meta.json")) else {}
            json.dump({"source_dataset": src, "source_render_meta": meta, "seed": a.seed, "stroke_change_counts": {str(k): v for k, v in ks.items()},
                       "fit": "fit_hhd_geometry.py: band/centre/px-char/stroke of a random HHD train line (hhd_train_geometry.json)"},
                      open(os.path.join(dst, "render_meta.json"), "w"), indent=1)
            print(f"done {dst}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sets", default="all", help="all or comma list of " + ",".join(SETS))
    p.add_argument("--seed", type=int, default=42); p.add_argument("--procs", type=int, default=14)
    p.add_argument("--preview", type=int, nargs="?", const=600, default=0, help="fit only the first N lines of shard 0, print before/after stats")
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
