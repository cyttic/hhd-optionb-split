# -*- coding: utf-8 -*-
"""Why do the synthetic-only models fail on Pinkas?

Models (3 seeds each, all TrOCR-base ViT + linear CTC):
  SYN  = synthetic only: WikiGen (LLMGen) text, 10 writer glyph sets, bigrams, fitted to HHD geometry, 50k lines  (the paper's Pinkas table)
  HHD  = HHD (Option-B = writer- and text-disjoint) train only
  FT   = SYN -> HHD Option-B train fine-tuning
Targets: Pinkas test pages (266 lines) vs HHD Option-B test (955 lines). Decoding: greedy and beam 12 + LM1 (BYP + WikiGen char 6-gram,
alpha 2.0, beta 6.0 = the HHD setting), identical for every model and target.

Analyses: (1) CER / letters-only CER / S-D-I decomposition / length ratio, per group and target; (2) per-letter error rates and top
confusions (SYN, greedy); (3) text side: OOV rate vs the LM text vocabulary, char-LM cross-entropy (bits/char), abbreviation tokens;
(4) image side: line width at 64 px vs the 2304 px input capacity, letter-body band, px per character, stroke width, background noise.

    python evaluation/diagnose_pinkas.py
-> evaluation/pinkas_diagnosis/{diagnosis.json, DIAGNOSIS.md, predictions.json}
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import io, json, math, os, re, statistics as st, sys, unicodedata
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import eval_lm_nohhd as E  # noqa: E402
import fit_hhd_geometry as GEO  # noqa: E402
import jiwer  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from datasets import load_dataset, load_from_disk  # noqa: E402
from PIL import Image  # noqa: E402

OUT = os.path.join(HERE, "pinkas_diagnosis"); os.makedirs(OUT, exist_ok=True)
GROUPS = {
    "SYN": ["cyttic/exp39-ctc-human10bi-hhdgeom-llmgen-50k", "cyttic/exp39-ctc-human10bi-hhdgeom-llmgen-50k-seed43",
            "cyttic/exp39-ctc-human10bi-hhdgeom-llmgen-50k-seed44"],
    "HHD": [f"cyttic/optionb-hhdonly-ctc-s{s}" for s in (42, 43, 44)],
    "FT": [f"cyttic/optionb-hhdft-human10bi-llmgen-50k-s{s}" for s in (42, 43, 44)],
}
ALPHA, BETA, BEAM = 2.0, 6.0, 12
HEB = set(chr(c) for c in range(0x05D0, 0x05EB))
CAP = 2304                                                     # 6 rows x 384 px at 64 px line height


def letters(t): return "".join(c for c in t if c in HEB)


def sdi(R, H):
    o = jiwer.process_characters(R, H); n = sum(len(r) for r in R)
    return {"S": o.substitutions / n, "D": o.deletions / n, "I": o.insertions / n, "len_ratio": sum(map(len, H)) / n,
            "empty_out": sum(1 for h in H if not h.strip()) / len(H)}


def per_letter(R, H):
    """letter -> [n_ref, n_correct]; (ref, hyp) substitution counts. Alignment on letters-only strings."""
    stat = defaultdict(lambda: [0, 0]); conf = Counter()
    Rl, Hl = [letters(r) for r in R], [letters(h) for h in H]
    keep = [i for i, r in enumerate(Rl) if r]
    o = jiwer.process_characters([Rl[i] for i in keep], [Hl[i] or " " for i in keep])
    for k, chunks in enumerate(o.alignments):
        r, h = Rl[keep[k]], (Hl[keep[k]] or " ")
        for c in chunks:
            if c.type in ("equal", "substitute", "delete"):
                for j in range(c.ref_start_idx, c.ref_end_idx):
                    stat[r[j]][0] += 1
                    if c.type == "equal": stat[r[j]][1] += 1
            if c.type == "substitute":
                for j, jj in zip(range(c.ref_start_idx, c.ref_end_idx), range(c.hyp_start_idx, c.hyp_end_idx)):
                    conf[(r[j], h[jj])] += 1
    return stat, conf


def geometry(images, texts):
    g = {"width64": [], "band": [], "pxchar": [], "stroke": [], "bg_std": [], "ink_frac": []}
    for im, t in zip(images, texts):
        a = np.asarray(im.convert("L")); h, w = a.shape
        g["width64"].append(w * 64 / h)
        b, s = GEO.band(a), GEO.stroke(a)
        ink = GEO.ink_of(a)
        if b is not None: g["band"].append((b[1] - b[0]) / h)
        if s is not None: g["stroke"].append(s * 64 / h)                  # stroke at the 64 px model scale
        g["pxchar"].append(w * 64 / h / max(1, len(t.replace(" ", ""))))
        g["bg_std"].append(float(a[~ink].std()) if (~ink).any() else 0.0); g["ink_frac"].append(float(ink.mean()))
    return g


def q(v): return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}


if __name__ == "__main__":
    pk = load_dataset("cyttic/pinkas-hebrew-lines", split="train")
    tp = [i for i, s in enumerate(pk["orig_split"]) if s == "test"]
    hhd = load_from_disk((DATA + "/hhd_optionb_split"))["test"]; assert len(hhd) == 955
    TG = {"pinkas": (pk, "pinkas", tp), "hhd": (hhd, "optionb_test", list(range(len(hhd))))}
    REF = {t: [d["text"][i] for i in idx] for t, (d, _, idx) in TG.items()}
    E.G["lm"] = lm = E.charlm.CharKN.load(os.path.join(E.LMDIR, "exp38_char6_bygen.npz")); E.BEAM = BEAM

    pred_f = os.path.join(OUT, "predictions.json")
    P = json.load(open(pred_f)) if os.path.exists(pred_f) else {}
    for g, ms in GROUPS.items():
        for m in ms:
            for t, (d, name, idx) in TG.items():
                key = f"{m}|{t}"
                if key in P: continue
                L, chars = E.logprobs(m, d, name); L = [L[i] for i in idx]; E.G["chars"] = chars
                P[key] = {"greedy": [E.greedy(lp, n, chars) for lp, n in L], "beam": E.decode(L, chars, lm, ALPHA, BETA)}
                json.dump(P, open(pred_f, "w"), ensure_ascii=False); print("decoded", key, flush=True)

    res = {"protocol": {"groups": GROUPS, "lm": "exp38_char6_bygen", "alpha": ALPHA, "beta": BETA, "beam": BEAM,
                        "pinkas": "test pages, 266 lines", "hhd": "Option-B test, 955 lines"}, "recognition": {}}
    for g, ms in GROUPS.items():
        for t in TG:
            for dec in ("greedy", "beam"):
                rows = []
                for m in ms:
                    H = P[f"{m}|{t}"][dec]; R = REF[t]
                    k = [i for i, r in enumerate(R) if r.strip()]; Rk, Hk = [R[i] for i in k], [H[i] for i in k]
                    kl = [i for i in k if letters(R[i])]
                    rows.append({"cer": jiwer.cer(Rk, Hk), "wer": jiwer.wer(Rk, Hk),
                                 "cer_letters": jiwer.cer([letters(R[i]) for i in kl], [letters(H[i]) for i in kl]), **sdi(Rk, Hk)})
                res["recognition"][f"{g}|{t}|{dec}"] = {k2: (st.mean(r[k2] for r in rows), st.stdev(r[k2] for r in rows)) for k2 in rows[0]}

    # per-letter, SYN seed 42 + HHD-only seed 42, greedy
    res["letters"] = {}
    for g in ("SYN", "HHD", "FT"):
        for t in TG:
            stat, conf = per_letter(REF[t], P[f"{GROUPS[g][0]}|{t}"]["greedy"])
            res["letters"][f"{g}|{t}"] = {"acc": {c: (n, ok / n) for c, (n, ok) in stat.items()},
                                          "top_conf": [(a, b, n) for (a, b), n in conf.most_common(15)]}

    # text side
    vocab = json.load(open(os.path.join(E.LMDIR, "exp38_words_bygen.json")))
    strip = lambda w: w.strip(".,?!:;-()/\"'״׳")
    res["text"] = {}
    for t in TG:
        toks = [strip(w) for r in REF[t] for w in E.charlm.normalize(r).split()]; toks = [w for w in toks if w]
        oov = [w for w in toks if w not in vocab]
        nll, n = 0.0, 0
        for r in REF[t]:
            s = E.charlm.normalize(r)
            for j, c in enumerate(s): nll -= lm.logprob(s[:j], c); n += 1
        abbr = sum(1 for r in REF[t] for w in r.split() if re.search(r"['\"׳״]", w))
        res["text"][t] = {"tokens": len(toks), "oov_token_rate": len(oov) / len(toks),
                          "oov_type_rate": len(set(oov)) / len(set(toks)), "bits_per_char": nll / n / math.log(2),
                          "abbrev_token_rate": abbr / sum(len(r.split()) for r in REF[t]),
                          "chars_per_line": st.mean(len(r) for r in REF[t]), "top_oov": Counter(oov).most_common(20)}

    # image side (+ synthetic training sample)
    syn = []
    for f in sorted(os.listdir((DATA + "/heb_human10bi_hhdgeom_llmgen_50k"))):
        if f.endswith(".parquet"):
            df = pd.read_parquet(os.path.join((DATA + "/heb_human10bi_hhdgeom_llmgen_50k"), f), columns=["image", "text"]).sample(200, random_state=42)
            syn += [(Image.open(io.BytesIO(c["bytes"] if isinstance(c, dict) else c)), t) for c, t in zip(df["image"], df["text"])]
    IMG = {"pinkas": ([pk[i]["image"] for i in tp], REF["pinkas"]), "hhd": (list(hhd["image"]), REF["hhd"]),
           "synthetic_50k": ([a for a, _ in syn], [b for _, b in syn])}
    res["image"] = {}
    for t, (ims, txt) in IMG.items():
        gm = geometry(ims, txt)
        res["image"][t] = {k: q(v) for k, v in gm.items()}
        res["image"][t]["frac_over_capacity"] = float(np.mean(np.array(gm["width64"]) > CAP))
        res["image"][t]["frac_width_lost"] = float(np.mean([max(0.0, w - CAP) / w for w in gm["width64"]]))
        if t != "synthetic_50k":
            over = np.array(gm["width64"]) > CAP; res["image"][t]["over_capacity_idx"] = np.where(over)[0].tolist()

    # CER on lines that fit vs exceed the encoder capacity (SYN, greedy, pooled seeds)
    over = set(res["image"]["pinkas"]["over_capacity_idx"]); R = REF["pinkas"]
    for name, sel in (("fits", [i for i in range(len(R)) if i not in over and R[i].strip()]), ("over", [i for i in sorted(over) if R[i].strip()])):
        if sel:
            v = [jiwer.cer([R[i] for i in sel], [P[f"{m}|pinkas"]["greedy"][i] for i in sel]) for m in GROUPS["SYN"]]
            res["image"]["pinkas"][f"syn_greedy_cer_{name}"] = (st.mean(v), len(sel))
    json.dump(res, open(os.path.join(OUT, "diagnosis.json"), "w"), ensure_ascii=False, indent=1)

    # report
    f4 = lambda x: f"{x:.4f}"; ms = lambda p: f"{p[0]:.4f} ± {p[1]:.4f}"
    md = ["# Pinkas failure diagnosis", "", f"Protocol: {json.dumps(res['protocol'], ensure_ascii=False)}", "",
          "## Recognition (mean ± sd over 3 seeds)", "", "| group | target | decoding | CER | letters-only CER | S | D | I | hyp/ref length | WER |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["recognition"].items():
        g, t, dec = k.split("|")
        md.append(f"| {g} | {t} | {dec} | {ms(v['cer'])} | {ms(v['cer_letters'])} | {f4(v['S'][0])} | {f4(v['D'][0])} | {f4(v['I'][0])} | {f4(v['len_ratio'][0])} | {ms(v['wer'])} |")
    md += ["", "## Text side", "", "| target | OOV tokens | OOV types | bits/char (LM1) | abbreviation tokens | chars/line |", "|---|---|---|---|---|---|"]
    for t, v in res["text"].items():
        md.append(f"| {t} | {f4(v['oov_token_rate'])} | {f4(v['oov_type_rate'])} | {f4(v['bits_per_char'])} | {f4(v['abbrev_token_rate'])} | {v['chars_per_line']:.1f} |")
    md += ["", "## Image side (median [p10, p90])", "", "| set | width @64px | band | px/char | stroke @64px | bg std | ink frac | over 2304 px | width lost |", "|---|---|---|---|---|---|---|---|---|"]
    for t, v in res["image"].items():
        c = lambda k: f"{v[k]['median']:.3f} [{v[k]['p10']:.2f}, {v[k]['p90']:.2f}]"
        md.append(f"| {t} | {c('width64')} | {c('band')} | {c('pxchar')} | {c('stroke')} | {c('bg_std')} | {c('ink_frac')} | {f4(v['frac_over_capacity'])} | {f4(v['frac_width_lost'])} |")
    for k in ("syn_greedy_cer_fits", "syn_greedy_cer_over"):
        if k in res["image"]["pinkas"]: md.append(f"\nPinkas SYN greedy CER, {k[-4:]}: {res['image']['pinkas'][k][0]:.4f} on {res['image']['pinkas'][k][1]} lines")
    md += ["", "## Per-letter accuracy, greedy, seed 42 (letters with >= 20 refs, worst 10 on Pinkas for SYN)", ""]
    a_p, a_h = res["letters"]["SYN|pinkas"]["acc"], res["letters"]["SYN|hhd"]["acc"]
    worst = sorted([c for c in a_p if a_p[c][0] >= 20], key=lambda c: a_p[c][1])[:10]
    md += ["| letter | n Pinkas | SYN acc Pinkas | SYN acc HHD | HHD-only acc Pinkas | FT acc Pinkas |", "|---|---|---|---|---|---|"]
    for c in worst:
        md.append(f"| {c} | {a_p[c][0]} | {f4(a_p[c][1])} | {f4(a_h.get(c, (0, float('nan')))[1])} | {f4(res['letters']['HHD|pinkas']['acc'].get(c, (0, float('nan')))[1])} | {f4(res['letters']['FT|pinkas']['acc'].get(c, (0, float('nan')))[1])} |")
    for k in ("SYN|pinkas", "SYN|hhd"):
        md += ["", f"Top confusions {k}: " + ", ".join(f"{a}→{b} {n}" for a, b, n in res["letters"][k]["top_conf"][:10])]
    md += ["", "Top OOV Pinkas: " + ", ".join(f"{w} {n}" for w, n in res["text"]["pinkas"]["top_oov"])]
    open(os.path.join(OUT, "DIAGNOSIS.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
