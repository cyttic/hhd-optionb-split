# -*- coding: utf-8 -*-
"""Mixed WebFonts dataset: 10 fonts x 25,000 lines = 250,000 lines per corpus (BYP, LLMGen), sliced from the existing
single-font datasets (render_webfonts10.py; every font of a corpus has the same lines in the same row order).

Font k (in FONTS order) contributes rows [k*25000, (k+1)*25000) of ITS dataset, so the 250k lines of the mix are 250k DIFFERENT
sentences (the whole corpus, each sentence rendered in exactly one font). Output shard j holds 2,500 rows of every font, shuffled
(seed 42), so every shard is a mix. Same schema as the sources: {image, text, style}.

    python build_webfonts10_mix.py            # both corpora
-> $DATA/heb_webfonts10mix_<byp|llmgen>_250k/train-0000j-of-00010.parquet
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import glob, json, os, random, sys

import pyarrow as pa
import pyarrow.parquet as pq

SRC = (DATA + "/heb_webfont_{slug}_{corpus}")
OUT = (DATA + "/heb_webfonts10mix_{corpus}_250k")
FONTS = ["anka", "ellinia", "ktavyad-medium", "ktavyad-bold", "gveretlevin", "nachlaot", "refoyl", "solitreo", "playpen", "danayad"]
PER_FONT, SHARDS = 25_000, 10
PER_SHARD_FONT = PER_FONT // SHARDS


def read_range(files, start, n):
    """rows [start, start+n) of the concatenation of the parquet files (row groups read as needed)."""
    out, pos, need_end = [], 0, start + n
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.metadata.num_row_groups):
            m = pf.metadata.row_group(g).num_rows
            lo, hi = max(start, pos), min(need_end, pos + m)
            if lo < hi:
                out.append(pf.read_row_group(g).slice(lo - pos, hi - lo))
            pos += m
            if pos >= need_end:
                return pa.concat_tables(out)
    return pa.concat_tables(out)


def main():
    for corpus in ("byp", "llmgen"):
        out = OUT.format(corpus=corpus); os.makedirs(out, exist_ok=True)
        files = {s: sorted(glob.glob(os.path.join(SRC.format(slug=s, corpus=corpus), "train-*.parquet"))) for s in FONTS}
        ref_text = None
        for j in range(SHARDS):
            parts = []
            for k, s in enumerate(FONTS):
                t = read_range(files[s], k * PER_FONT + j * PER_SHARD_FONT, PER_SHARD_FONT)
                assert t.num_rows == PER_SHARD_FONT, (s, j, t.num_rows)
                parts.append(t)
            tab = pa.concat_tables(parts)
            idx = list(range(tab.num_rows)); random.Random(42 + j).shuffle(idx)
            tab = tab.take(pa.array(idx))
            pq.write_table(tab, os.path.join(out, f"train-{j:05d}-of-{SHARDS:05d}.parquet"), row_group_size=5000)
            print(f"{corpus} shard {j + 1}/{SHARDS}: {tab.num_rows} rows", flush=True)
        json.dump({"corpus": corpus, "fonts": FONTS, "per_font": PER_FONT, "rows": PER_FONT * len(FONTS), "source": SRC,
                   "rule": "font k takes rows [k*25000,(k+1)*25000) of its single-font dataset; each shard = 2500 rows of every font, shuffled"},
                  open(os.path.join(out, "render_meta.json"), "w"), indent=1)
        print("done", out, flush=True)


if __name__ == "__main__":
    main()
