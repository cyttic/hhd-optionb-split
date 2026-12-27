# -*- coding: utf-8 -*-
"""Size ablation: random NESTED subsets of the six fitted 250k sets (the ones reported with LM1).

For every corpus the three font sets share the same sentences row by row (uni / bi identical, WebFonts differ only in ״ ׳ vs " ' glyphs) and the
same style order (row i of style k), so ONE row selection per corpus is applied to all three: the paired design of the 250k grid is kept.
Selection: per style (25,000 rows each), a random permutation (seed 42); the size-N subset takes its first N/10 rows of every style, so
1k ⊂ 5k ⊂ 10k ⊂ 25k ⊂ 50k ⊂ 100k ⊂ 250k. Rows keep their original order in the output.

    python rendering/build_size_subsets.py 50 [100 150 200] [--push]
-> $DATA/heb_{set}_hhdgeom_{corpus}_{N}k/train-0000k-of-0000n.parquet + subset_meta.json (+ selected_rows.json)
   --push: PUBLIC cyttic/heb-{set}-hhdgeom-{corpus}-{N}k
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse, glob, json, os

import numpy as np
import pyarrow as pa, pyarrow.parquet as pq

DS = DATA
SETS = {"webfonts10mix": ("webfonts10mix", "10 web handwriting fonts (machine)"),
        "human10uninoaug": ("human10uninoaug", "10 human handwriting fonts, unigram rendering without augmentation"),
        "human10bi": ("human10bi", "10 human handwriting styles, DiffusionPen bigrams + font unigrams")}
CORPORA = {"byp": "BYP (Ben-Yehuda Project)", "llmgen": "DictaGen (LLMGen)"}
SEED, PER_STYLE_FULL, ROWS_PER_SHARD = 42, 25000, 10000


def source(s, c): return sorted(glob.glob(os.path.join(DS, f"heb_{s}_hhdgeom_{c}_250k", "train-*.parquet")))


def selection(c, n_k):
    """global row indices of the n_k-thousand subset; the style of a row is taken from the unigram set (same order in all three)"""
    styles = np.concatenate([pq.read_table(f, columns=["style"])["style"].to_numpy(zero_copy_only=False) for f in source("human10uninoaug", c)])
    rng = np.random.default_rng(SEED); per = n_k * 1000 // 10; keep = []
    for st in sorted(set(styles)):
        rows = np.where(styles == st)[0]; assert len(rows) == PER_STYLE_FULL, (st, len(rows))
        keep.append(rows[rng.permutation(len(rows))[:per]])      # same permutation for every size -> nested
    return np.sort(np.concatenate(keep)), styles


def card(s, c, n_k, repo, n_rows):
    return f"""---
pretty_name: {SETS[s][1]}, fitted to HHD geometry, {CORPORA[c]} text, {n_k}k-line random subset
task_categories:
- image-to-text
language:
- he
---
# {repo.split('/')[1]}

**{n_rows:,} lines** = a random subset of [`cyttic/heb-{s}-hhdgeom-{c}-250k`](https://huggingface.co/datasets/cyttic/heb-{s}-hhdgeom-{c}-250k)
({SETS[s][1]}, {CORPORA[c]} text, fitted to the geometry of real HHD train lines): **{n_rows // 10:,} lines per style**, 10 styles.

- **Nested:** per style a random permutation of its 25,000 rows (seed {SEED}); the {n_k}k subset takes the first {n_rows // 10:,}, so the
  1k / 5k / 10k / 25k / 50k / 100k subsets are contained in each other and in the 250k set.
- **Paired:** the same rows are selected in the machine, unigram and bigram sets of this corpus, which hold the same sentences row by row.
- Images, text and style unchanged; rows in their original order. Columns `image`, `text`, `style`. `selected_rows.json` = the row indices in the 250k set.
- Built by `TrOCR_Hebrew/exp39/build_size_subsets.py` (size ablation of exp39).
"""


def main(a):
    from huggingface_hub import HfApi
    api = HfApi() if a.push else None
    for c in CORPORA:
        for n_k in a.sizes:
            idx, _ = selection(c, n_k)
            for s in SETS:
                files = source(s, c); assert len(files) == 10, (s, c, len(files))
                out = os.path.join(DS, f"heb_{s}_hhdgeom_{c}_{n_k}k"); os.makedirs(out, exist_ok=True)
                n_sh = -(-len(idx) // ROWS_PER_SHARD); buf, off, k, done = [], 0, 0, 0
                for f in files:                                   # shard by shard: never more than one 25k shard in memory
                    t = pq.read_table(f); m = idx[(idx >= off) & (idx < off + t.num_rows)] - off; off += t.num_rows
                    buf.append(t.take(pa.array(m)))
                    while sum(b.num_rows for b in buf) >= ROWS_PER_SHARD or (off == 250000 and buf and sum(b.num_rows for b in buf)):
                        tb = pa.concat_tables(buf); w, rest = tb.slice(0, ROWS_PER_SHARD), tb.slice(ROWS_PER_SHARD)
                        pq.write_table(w, os.path.join(out, f"train-{k:05d}-of-{n_sh:05d}.parquet")); k += 1; done += w.num_rows
                        buf = [rest] if rest.num_rows else []
                    del t
                assert off == 250000 and done == len(idx) and k == n_sh, (off, done, k)
                json.dump({"rows": idx.tolist()}, open(os.path.join(out, "selected_rows.json"), "w"))
                repo = f"cyttic/heb-{s}-hhdgeom-{c}-{n_k}k"
                json.dump({"source": f"cyttic/heb-{s}-hhdgeom-{c}-250k", "lines": int(len(idx)), "lines_per_style": n_k * 100, "seed": SEED,
                           "nested": "per-style permutation, first N/10 rows", "script": "TrOCR_Hebrew/exp39/build_size_subsets.py"},
                          open(os.path.join(out, "subset_meta.json"), "w"), indent=1)
                open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(card(s, c, n_k, repo, len(idx)))
                print(out, len(idx), "lines,", n_sh, "shards", flush=True)
                if a.push:
                    api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)     # PUBLIC
                    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=out, commit_message=f"{n_k}k random nested subset (size ablation)")
                    print("pushed ->", f"https://huggingface.co/datasets/{repo}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("sizes", type=int, nargs="+"); p.add_argument("--push", action="store_true")
    main(p.parse_args())
