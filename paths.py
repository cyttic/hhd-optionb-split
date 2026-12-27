"""Shared locations. Every script imports this module; override the folders with environment variables.

HTR_DATA         rendered datasets, one folder per dataset (default: ./datasets)
HTR_FILES        text corpora and downloaded Ben-Yehuda texts (default: ./data)
HTR_FONTS        fonts: webfonts/flat, webfonts/flat10_patched, participants/ (default: ./fonts)
DIFFUSIONPEN_DIR clone of https://github.com/koninik/DiffusionPen plus the fine-tuned weights (default: ./DiffusionPen)
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("HTR_DATA", os.path.join(REPO, "datasets"))
FILES = os.environ.get("HTR_FILES", os.path.join(REPO, "data"))
FONTS_ROOT = os.environ.get("HTR_FONTS", os.path.join(REPO, "fonts"))
DIFFUSIONPEN = os.environ.get("DIFFUSIONPEN_DIR", os.path.join(REPO, "DiffusionPen"))
LM_DIR = os.path.join(REPO, "evaluation", "lm")
HHD_GEOMETRY = os.path.join(REPO, "data", "hhd_train_geometry.json")

for _d in ("text_corpora", "diffusionpen", "rendering", "split", "evaluation", "metrics"):
    _p = os.path.join(REPO, _d)
    if _p not in sys.path:
        sys.path.append(_p)
