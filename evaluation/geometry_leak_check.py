# -*- coding: utf-8 -*-
"""Does it matter that the fitting targets (hhd_train_geometry.json: 3,000 random lines of the ORIGINAL HHD train split) include lines of
writers that are in the Option-B TEST set (17.6% of the original train lines)?  Training-free check (2026-12-20).

A. Target level.  Pools: G3000 (used for every fitted dataset of the paper), GB = the 4,821 Option-B train lines (writer- and
   paragraph-disjoint from the test; evaluation/hhd_optionb_train_geometry.json), GT = the 955 Option-B TEST lines (measured here).
   If the leak helped, G3000 would be closer to GT than a clean pool is. Distances to GT per attribute (KS D, Wasserstein-1) and jointly
   (energy distance on the 4 standardised attributes), compared with the distribution of the same distances for 200 random 3,000-line
   subsets of GB (the noise baseline for a clean pool of the same size).
B. Output level.  2,000 unfitted lines (WikiGen text, writer bigrams; 200 per writer, shard 0 of cyttic/heb-human10bi-llmgen-250k) fitted
   with fit_hhd_geometry.fit three times: pool G3000 draw seed 42, pool G3000 draw seed 43 (noise baseline), pool GB draw seed 42.
   Compared: the measured geometry of the outputs and their HWD to the HHD Option-B test set (metrics/score_hwd.py protocol).

    python evaluation/geometry_leak_check.py
-> evaluation/geometry_leak_check/results.json
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import io, json, os, random, sys, zlib
from multiprocessing import get_context

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.stats import ks_2samp, wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "geometry_leak_check"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import fit_hhd_geometry as GEO  # noqa: E402

ATTR = ("band", "center", "pxchar", "stroke")
UNFITTED_SHARD = sys.argv[1] if len(sys.argv) > 1 else None   # local path of train-00000-of-00010.parquet of cyttic/heb-human10bi-llmgen-250k


def measure_hhd(img, text):
    """= hhd_train_geometry.json: line resized to 64 px height, then fit_hhd_geometry.band / stroke"""
    im = img.convert("L"); w, h = im.size
    im = im.resize((max(1, round(w * 64 / h)), 64), Image.LANCZOS); a = np.asarray(im)
    b, s = GEO.band(a), GEO.stroke(a); n = len(text.replace(" ", ""))
    if b is None or s is None or n == 0: return None
    return {"band": (b[1] - b[0]) / 64, "center": (b[0] + b[1]) / 2 / 64, "pxchar": a.shape[1] / n, "stroke": s}


def arr(rows): return {k: np.array([r[k] for r in rows], float) for k in ATTR}


def energy(X, Y, rng, m=1500):
    X = X[rng.choice(len(X), min(m, len(X)), replace=False)]; Y = Y[rng.choice(len(Y), min(m, len(Y)), replace=False)]
    d = lambda A, B: np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).mean()
    return float(2 * d(X, Y) - d(X, X) - d(Y, Y))


def part_a():
    from datasets import load_from_disk
    ob = load_from_disk((DATA + "/hhd_optionb_split"))
    GB = json.load(open(os.path.join(REPO, "data", "hhd_optionb_train_geometry.json")))["rows"]
    # method check: re-measure the first 300 Option-B train lines and compare with the stored rows
    chk = [measure_hhd(ob["train"][i]["image"], ob["train"][i]["text"]) for i in range(300)]
    dev = max(abs(c[k] - g[k]) for c, g in zip(chk, GB[:300]) if c for k in ATTR)
    print(f"method check (300 Option-B train lines vs stored json): max |diff| = {dev:.6f}", flush=True)
    GT = [g for g in (measure_hhd(ex["image"], ex["text"]) for ex in ob["test"]) if g]
    G3 = json.load(open(HHD_GEOMETRY))["rows"]
    A3, AB, AT = arr(G3), arr(GB), arr(GT)
    mu = {k: AB[k].mean() for k in ATTR}; sd = {k: AB[k].std() for k in ATTR}
    Z = lambda A: np.stack([(A[k] - mu[k]) / sd[k] for k in ATTR], 1)
    rng = np.random.default_rng(0)
    res = {"n": {"G3000": len(G3), "GB": len(GB), "GT": len(GT)}, "method_check_max_abs_diff": dev, "attributes": {}}
    for k in ATTR:
        sub = [rng.choice(AB[k], 3000, replace=False) for _ in range(200)]
        r = {"median": {"G3000": float(np.median(A3[k])), "GB": float(np.median(AB[k])), "GT": float(np.median(AT[k]))},
             "KS_D_to_test": {"G3000": float(ks_2samp(A3[k], AT[k]).statistic), "GB": float(ks_2samp(AB[k], AT[k]).statistic)},
             "W1_to_test": {"G3000": float(wasserstein_distance(A3[k], AT[k])), "GB": float(wasserstein_distance(AB[k], AT[k]))},
             "W1_to_test_GB3000_subsets_p5_p50_p95": [float(np.percentile([wasserstein_distance(s, AT[k]) for s in sub], q)) for q in (5, 50, 95)]}
        res["attributes"][k] = r
    Z3, ZB, ZT = Z(A3), Z(AB), Z(AT)
    e3 = [energy(Z3, ZT, np.random.default_rng(s)) for s in range(5)]; eb = [energy(ZB, ZT, np.random.default_rng(s)) for s in range(5)]
    base = [energy(ZB[np.random.default_rng(100 + s).choice(len(ZB), 3000, replace=False)], ZT, np.random.default_rng(s)) for s in range(40)]
    res["joint_energy_to_test"] = {"G3000": float(np.mean(e3)), "GB": float(np.mean(eb)),
                                   "GB3000_subsets_p5_p50_p95": [float(np.percentile(base, q)) for q in (5, 50, 95)]}
    return res, G3, GB


def _fit_job(args):
    png, text, pool_name, seed, i = args
    GEO.GEOM = POOLS[pool_name]
    return GEO.fit(png, text, random.Random(zlib.crc32(f"{seed}:{pool_name}:{i}".encode())))[0]


def part_b(G3, GB):
    global POOLS
    POOLS = {"G3000": G3, "GB": GB}
    t = pq.read_table(UNFITTED_SHARD).to_pylist()
    by = {}
    for i, r in enumerate(t): by.setdefault(r["style"], []).append(i)
    rng = random.Random(7); idx = sorted(i for s in sorted(by) for i in rng.sample(by[s], 200))
    rows = [t[i] for i in idx]; del t
    arms = {"G3000_s42": ("G3000", 42), "G3000_s43": ("G3000", 43), "GB_s42": ("GB", 42)}
    fitted = {}
    with get_context("fork").Pool(14) as pool:
        for name, (pn, seed) in arms.items():
            fitted[name] = pool.map(_fit_job, [(r["image"]["bytes"], r["text"], pn, seed, i) for i, r in enumerate(rows)], chunksize=32)
            print(f"fitted {name}", flush=True)
    texts = [r["text"] for r in rows]
    geo = {n: arr([g for g in (measure_hhd(Image.open(io.BytesIO(p)), tx) for p, tx in zip(ps, texts)) if g]) for n, ps in fitted.items()}
    out = {"n_lines": len(rows), "output_geometry_median": {n: {k: float(np.median(g[k])) for k in ATTR} for n, g in geo.items()},
           "output_KS_D": {pair: {k: float(ks_2samp(geo[a][k], geo[b][k]).statistic) for k in ATTR}
                           for pair, (a, b) in {"G3000_s42 vs GB_s42 (pool effect)": ("G3000_s42", "GB_s42"),
                                                "G3000_s42 vs G3000_s43 (draw noise)": ("G3000_s42", "G3000_s43")}.items()}}
    # HWD to the HHD Option-B test set (exp39/score_hwd.py protocol)
    import torch
    import score_hwd as HW
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net = HW.load_backbone(dev)
    mu_ref = np.load(os.path.join(REPO, "metrics", "hwd", "_reference.npz"))["mu"]
    out["HWD_to_HHD_test"] = {}
    for n, ps in fitted.items():
        mu, _ = HW.mean_features(net, [Image.open(io.BytesIO(p)) for p in ps], dev)
        out["HWD_to_HHD_test"][n] = float(np.linalg.norm(mu - mu_ref))
    for n in list(fitted)[:3]:                                   # small visual check: first 6 lines of each arm
        ims = [Image.open(io.BytesIO(p)).convert("L") for p in fitted[n][:6]]; Wd = max(im.width for im in ims)
        sheet = Image.new("L", (Wd, 70 * len(ims)), 255)
        for q, im in enumerate(ims): sheet.paste(im, (Wd - im.width, 70 * q))
        sheet.save(os.path.join(OUT, f"preview_{n}.png"))
    return out


if __name__ == "__main__":
    A, G3, GB = part_a()
    json.dump({"A": A}, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print(json.dumps(A, indent=1), flush=True)
    if UNFITTED_SHARD:
        B = part_b(G3, GB)
        json.dump({"A": A, "B": B}, open(os.path.join(OUT, "results.json"), "w"), indent=1)
        print(json.dumps(B, indent=1), flush=True)
