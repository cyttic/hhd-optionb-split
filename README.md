# Synthetic handwriting for Hebrew text recognition

Code for generating synthetic Hebrew handwriting, training TrOCR-CTC+LM recognizers on it, and testing whether training-free
metrics predict the recognition error. Evaluation uses a split of the Hebrew Handwritten Dataset (HHD) in which the training and
test sets share **no writers and no texts** ("Option B" in the file names).

## Names used in the code

| Paper | Code and Hugging Face names |
|---|---|
| WikiGen | `llmgen`, `LLMGen`, `DictaGen`, `sentences_llm3*` |
| BYP | `byp` |
| Machine fonts | `webfonts10mix` |
| Writer glyph sets, unigrams | `human10uni` (unfitted), `human10uninoaug` (fitted) |
| Writer glyph sets, bigrams | `human10bi` |
| Fitted to the HHD geometry | `hhdgeom` |
| HHD, writer- and text-disjoint | `optionb` |
| Language model for synthetic-only / HHD-only / fine-tuned models | `bygen` / `optbhhdfull` / `optbbygenfull` |

## Folders

| Folder | Contents |
|---|---|
| `data/` | HHD split table, geometry measurements of HHD lines, list of the 2,993 Ben-Yehuda works |
| `text_corpora/` | BYP download and filtering; WikiGen generation through the OpenAI Batch API |
| `diffusionpen/` | Bigram training set, DiffusionPen fine-tuning notebook, recognizer-verified bigram bank |
| `rendering/` | Line rendering, geometric fitting, size subsets, mixed corpus |
| `split/` | Construction of the HHD split |
| `notebooks/` | Training notebooks (Colab), one per model |
| `evaluation/` | Character language model, greedy and beam-search decoding, Pinkas analysis, geometry check |
| `metrics/` | Coverage, density, precision, Vendi, IntDiv, PAD, KID (DINOv2) and HWD |

## Setup

```bash
pip install -r requirements.txt
```

The code was run with Python 3.11. Folders are set in `paths.py` and can be overridden with `HTR_DATA`, `HTR_FILES`, `HTR_FONTS`
and `DIFFUSIONPEN_DIR`. The bigram steps also need a clone of [DiffusionPen](https://github.com/koninik/DiffusionPen).

## Steps

```bash
# 1. text
python text_corpora/download_benyehuda.py
python text_corpora/build_byp_punct.py
python text_corpora/build_byp_lenmatched.py
python text_corpora/openai_batch_sentences_punct.py --help      # WikiGen; needs OPENAI_API_KEY and seed_words.txt

# 2. bigrams
python diffusionpen/build_bigram_ds_new10.py                    # then diffusionpen/finetune_bigrams_new10_vanilla_kaggle.ipynb
python diffusionpen/build_bank_new10.py

# 3. lines
python rendering/patch_webfonts10.py
python rendering/render_webfonts10.py
python rendering/build_webfonts10_mix.py
python rendering/render_human10_unigram.py                      # --noaug for the set that is later fitted
python rendering/render_human10_bigram.py
python rendering/fit_hhd_geometry.py --sets all                 # and --sets human10uninoaug_byp,human10uninoaug_llmgen
python rendering/build_size_subsets.py 50 100
python rendering/build_mix_corpora.py

# 4. training: notebooks/

# 5. language models and evaluation
python evaluation/build_exp38_lm.py bygen                       # also optbhhdfull, optbbygenfull
python evaluation/eval_optionb_synth.py
python evaluation/eval_optionb_ft_lms.py
python evaluation/diagnose_pinkas.py
python evaluation/pinkas_beam4.py

# 6. metrics
python metrics/score_optionb_plain.py                           # unfitted datasets; --merge afterwards
python metrics/score_optionb_diversity.py                       # fitted datasets; --merge afterwards
python metrics/score_hwd.py                                     # --corr for the rank correlations
python metrics/score_pinkas_ref_metrics.py
python metrics/score_hwd_pinkas.py
```

## Experiments

| Experiment | Files |
|---|---|
| HHD-only reference | `notebooks/optionb_hhdonly_ctc_s{42,43,44}_colab.ipynb` |
| Effect of glyph type (unfitted, 250K) | `notebooks/exp39_{webfonts10mix,human10uni,human10bi}_{byp,llmgen}_colab.ipynb` |
| Geometric fitting (250K) | `notebooks/exp39_{webfonts10mix,human10uninoaug,human10bi}_hhdgeom_{byp,llmgen}_colab.ipynb` |
| Training set size (50K, 100K) | `notebooks/exp39_*_hhdgeom_*_{50k,100k}_colab.ipynb` |
| Corpus mixing | `notebooks/exp39_human10bi_hhdgeom_byp125k_llmgen125k_colab.ipynb` |
| Fine-tuning on HHD | `notebooks/optionb_hhdft_human10bi_llmgen_50k_s{42,43,44}_colab.ipynb` |
| Out-of-domain test (Pinkas) | `evaluation/diagnose_pinkas.py`, `evaluation/pinkas_beam4.py` |
| Metrics and correlations | `metrics/` |

The synthetic-only notebooks print results on an earlier HHD split. The numbers for the split used here come from
`evaluation/eval_optionb_synth.py`, which decodes the same trained models again.

## Models and datasets

On Hugging Face under [`cyttic`](https://huggingface.co/cyttic):

- synthetic datasets: `cyttic/heb-{glyphs}[-hhdgeom]-{byp,llmgen}-{50k,100k,250k}`
- synthetic-only models: `cyttic/exp39-ctc-{glyphs}[-hhdgeom]-{byp,llmgen}[-50k,-100k]` (no suffix = 250K)
- HHD-only and fine-tuned models: `cyttic/optionb-hhdonly-ctc-s{seed}`, `cyttic/optionb-hhdft-human10bi-llmgen-50k-s{seed}`
- bigram generator: `cyttic/diffusionpen-new10-vanilla`

## Notes

- This repository has no HHD or Pinkas images or transcripts, and no participant fonts. Without the fonts, use the rendered datasets above.
- `data/hhd_train_geometry.json` was measured on 3,000 HHD lines sampled before the final split; 522 of them come from 98 writers of
  the current test set. `evaluation/geometry_leak_check.py` compares it with a sample from the training set only.
- The recognizer that verifies the bigrams was trained on real handwriting that includes most HHD writers.
- `diffusionpen/train_hebrew.py` and `diffusionpen/build_char_bank.py` are based on DiffusionPen (MIT, see `diffusionpen/LICENSE-DiffusionPen`).
