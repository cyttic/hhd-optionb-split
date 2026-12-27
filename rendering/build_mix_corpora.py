# -*- coding: utf-8 -*-
"""Corpus-mix experiment: a random 125k sample of BYP + a random 125k sample of DictaGen, one setup = human bigrams
(10 authors), fitted. Built from the two fitted 250k sets, nothing rendered anew.

Selection = build_size_subsets.selection(corpus, 125): per style a random permutation of its 25,000 rows (seed 42), the first 12,500 taken,
so the BYP and DictaGen halves contain the 50k / 100k size-ablation subsets of their corpus. 12,500 x 10 styles x 2 corpora = 250,000 lines,
25,000 per style. BYP shards first (13), then DictaGen (13); rows in their original order; added column `corpus` (byp / llmgen).

    python rendering/build_mix_corpora.py [--push]
-> $DATA/heb_human10bi_hhdgeom_byp125k_llmgen125k/   --push: PUBLIC cyttic/heb-human10bi-hhdgeom-byp125k-llmgen125k
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse, json, os

import numpy as np
import pyarrow as pa, pyarrow.parquet as pq

from build_size_subsets import DS, SEED, ROWS_PER_SHARD, selection, source

SET, N_K = "human10bi", 125
NAME, REPO = "heb_human10bi_hhdgeom_byp125k_llmgen125k", "cyttic/heb-human10bi-hhdgeom-byp125k-llmgen125k"
CARD = f"""---
pretty_name: 10 human handwriting styles (DiffusionPen bigrams), fitted to HHD geometry, 125k BYP + 125k DictaGen lines
task_categories:
- image-to-text
language:
- he
---
# {REPO.split('/')[1]}

**250,000 lines** = a random **125k** sample of [`cyttic/heb-human10bi-hhdgeom-byp-250k`](https://huggingface.co/datasets/cyttic/heb-human10bi-hhdgeom-byp-250k)
(BYP text) + a random **125k** sample of [`cyttic/heb-human10bi-hhdgeom-llmgen-250k`](https://huggingface.co/datasets/cyttic/heb-human10bi-hhdgeom-llmgen-250k)
(DictaGen text). Both: 10 human handwriting styles (DiffusionPen bigrams + font unigrams), fitted to the geometry of real HHD train lines.

- Per corpus and style a random permutation of its 25,000 rows (seed {SEED}), the first 12,500 taken: 12,500 x 10 styles x 2 corpora,
  **25,000 lines per style**. Each half contains the 50k / 100k size-ablation subsets of its corpus (same permutation).
- Images, text and style unchanged. Columns `image`, `text`, `style`, `corpus` (`byp` / `llmgen`). Shards 0-12 = BYP, 13-25 = DictaGen.
  `selected_rows.json` = the row indices in each 250k source set.
- Built by `TrOCR_Hebrew/exp39/build_mix_corpora.py`.
"""


def main(a):
    out = os.path.join(DS, NAME); os.makedirs(out, exist_ok=True)
    sel = {c: selection(c, N_K)[0] for c in ("byp", "llmgen")}
    n_sh = sum(-(-len(i) // ROWS_PER_SHARD) for i in sel.values()); k = 0; counts = {}
    for c, idx in sel.items():
        assert len(idx) == N_K * 1000, (c, len(idx))
        buf, off = [], 0
        for f in source(SET, c):                                   # one 25k source shard in memory at a time
            t = pq.read_table(f); m = idx[(idx >= off) & (idx < off + t.num_rows)] - off; off += t.num_rows
            buf.append(t.take(pa.array(m))); del t
            while sum(b.num_rows for b in buf) >= ROWS_PER_SHARD or (off == 250000 and sum(b.num_rows for b in buf)):
                tb = pa.concat_tables(buf); w, rest = tb.slice(0, ROWS_PER_SHARD), tb.slice(ROWS_PER_SHARD)
                w = w.append_column("corpus", pa.array([c] * w.num_rows))
                pq.write_table(w, os.path.join(out, f"train-{k:05d}-of-{n_sh:05d}.parquet")); k += 1
                for s in w["style"].to_pylist(): counts[s] = counts.get(s, 0) + 1
                buf = [rest] if rest.num_rows else []
        assert off == 250000, off
        print(c, len(idx), "rows", flush=True)
    assert k == n_sh and sum(counts.values()) == 250000 and len(counts) == 10 and set(counts.values()) == {25000}, (k, counts)
    json.dump({c: i.tolist() for c, i in sel.items()}, open(os.path.join(out, "selected_rows.json"), "w"))
    json.dump({"sources": {c: f"cyttic/heb-{SET}-hhdgeom-{c}-250k" for c in sel}, "lines": 250000, "lines_per_style_per_corpus": 12500, "seed": SEED,
               "selection": "build_size_subsets.selection(corpus, 125)", "script": "TrOCR_Hebrew/exp39/build_mix_corpora.py"},
              open(os.path.join(out, "subset_meta.json"), "w"), indent=1)
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(CARD)
    print(out, k, "shards; per style", counts, flush=True)
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi(); api.create_repo(REPO, repo_type="dataset", private=False, exist_ok=True)     # PUBLIC
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=out, commit_message="125k BYP + 125k DictaGen, human bigrams, fitted")
        print("pushed ->", f"https://huggingface.co/datasets/{REPO}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--push", action="store_true"); main(p.parse_args())
