#!/usr/bin/env python3
"""Paragraph- AND writer-disjoint HHD split ("Option B", option_B_split_stratified.csv) mapped onto our HHD line images.

cyttic/trocr-hebrew-matan (our "HHD test") is NOT the official HHD split: to_parquet_pairs.py pooled train_pairs + tests and split
WRITERS 80/20 at random (seed 42). This script rebuilds that exact row -> line-file order (verified: texts and writers match row by row),
labels every line by its form from the CSV and writes the new split.

CSV fix: 3 forms carry a wrong paragraph number in the CSV (the line texts prove the file names right):
  w11_F_2_form13 (CSV: form19), w158_M_1_form5 (CSV: form15), w302_M_1_form35 (CSV: form15).
They are labelled by writer side + true paragraph; w302 is a train writer and paragraph 35 a test paragraph -> dropped.

    python split/build_optionb.py [--push]
-> hhd_split2/optionB_lines.json, $DATA/hhd_optionb_split; --push -> PUBLIC cyttic/hhd-optionb-split
Result: train 4,821 lines / 428 writers / 640 forms / 40 paragraphs; test 955 / 117 / 126 / 10; dropped 419 lines (60 forms).
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse, glob, json, os, random
import pandas as pd
from datasets import load_dataset, concatenate_datasets, DatasetDict

HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = [(DATA + "/hhd_lines/train_pairs"), (DATA + "/hhd_lines/tests")]   # = to_parquet_pairs.py defaults
FIX = {"w11_F_2_form13", "w158_M_1_form5", "w302_M_1_form35"}


def matan_files():
    """line file of every row of cyttic/trocr-hebrew-matan, in row order (replays to_parquet_pairs.py)"""
    rows, seen = [], set()
    for d in DIRS:
        for p in sorted(glob.glob(os.path.join(d, "*.png"))):
            g = os.path.splitext(p)[0] + ".gt.txt"; b = os.path.basename(p)[:-4]
            if not os.path.exists(g) or b in seen: continue
            t = open(g, encoding="utf-8").read().strip()
            if t: rows.append((b, t, b.split("_", 1)[0])); seen.add(b)
    W = sorted({r[2] for r in rows}); random.Random(42).shuffle(W); te = set(W[:max(1, round(len(W) * 0.2))])
    return {"train": [r for r in rows if r[2] not in te], "test": [r for r in rows if r[2] in te]}


def main(a):
    c = pd.read_csv(os.path.join(REPO, "data", "option_B_split_stratified.csv")); c["form"] = c.File.str[:-4]
    lab = dict(zip(c.form, c.OptionB_Set))
    TP, TW = set(c[c.OptionB_Set == "test"].Paragraph), set(c[c.OptionB_Set == "test"].Writer)

    def label(form):
        if form not in FIX: return lab[form]
        w, p = int(form.split("_")[0][1:]), int(form.split("form")[1]); s = "test" if w in TW else "train"
        return s if (p in TP) == (s == "test") else "dropped"

    d = load_dataset("cyttic/trocr-hebrew-matan"); M = matan_files()
    for sp in M: assert [r[1] for r in M[sp]] == d[sp]["text"] and [r[2] for r in M[sp]] == d[sp]["writer"], sp
    rows = {"train": [], "test": [], "dropped": []}
    for sp in M:
        for i, (f, t, w) in enumerate(M[sp]): rows[label(f.split("_line_")[0])].append({"hf_split": sp, "hf_index": i, "file": f, "text": t, "writer": w})
    par = lambda r: int(r["file"].split("form")[1].split("_")[0])
    assert not {r["writer"] for r in rows["train"]} & {r["writer"] for r in rows["test"]}
    assert not {par(r) for r in rows["train"]} & {par(r) for r in rows["test"]}
    json.dump(rows, open(os.path.join(HERE, "optionB_lines.json"), "w"), ensure_ascii=False)
    out = {}
    for s in ("train", "test"):
        parts = []
        for sp in ("train", "test"):
            sel = [r for r in rows[s] if r["hf_split"] == sp]
            parts.append(d[sp].select([r["hf_index"] for r in sel]).add_column("form", [r["file"].split("_line_")[0] for r in sel]).add_column("paragraph", [par(r) for r in sel]))
        out[s] = concatenate_datasets(parts)
    dd = DatasetDict(out); print(dd, {k: len(v) for k, v in rows.items()})
    dd.save_to_disk((DATA + "/hhd_optionb_split"))
    if a.push: dd.push_to_hub("cyttic/hhd-optionb-split", private=False)   # PUBLIC


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--push", action="store_true"); main(p.parse_args())
