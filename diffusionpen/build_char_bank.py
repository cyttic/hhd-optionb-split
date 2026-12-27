#!/usr/bin/env python3
"""
Build a handwritten Hebrew CHARACTER BANK with DiffusionPen.

Generates N diverse variants of each Hebrew letter (one writer/style), crops each
to its ink, and stores them as the reusable primitive for composing words later:

    char_bank/<codepoint>/<i>.png     ink-cropped, full 64px height (baseline kept)
    char_bank/manifest.json           {letter: {"cp": hex, "files": [...]}}
    char_bank/_contact_sheet.png      QC: rows = letters, cols = variants

Pay diffusion's slow cost ONCE here; word assembly afterwards is just pasting.

Usage:
    python build_char_bank.py                              # 12 variants, style 0
    python build_char_bank.py --variants 20 --style 0
    python build_char_bank.py --save_path ./hebrew_poc_model --out char_bank
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import *  # noqa: E402,F401,F403  (folders; edit paths.py or set the environment variables)
import argparse, copy, json, os
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from PIL import Image, ImageOps
from diffusers import AutoencoderKL, DDIMScheduler
from transformers import CanineTokenizer, CanineModel

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DIFFUSIONPEN
_sys.path.append(DIFFUSIONPEN)   # unet, feature_extractor, utils from the DiffusionPen clone
from train_hebrew import Diffusion
from unet import UNetModel
from feature_extractor import ImageEncoder

REPO = os.path.dirname(os.path.abspath(__file__))
STYLE_CLASSES = 280
LETTERS = "אבגדהוזחטיכךלמםנןסעפףצץקרשת"  # 22 + 5 finals (display order; final forms last)


def build_args(cli):
    return argparse.Namespace(
        model_name='diffusionpen', unet='unet_latent', img_size=(64, 256),
        channels=4, emb_dim=320, num_heads=4, num_res_blocks=1,
        latent=True, color=True, dataparallel=False, mix_rate=None,
        interpolation=False, img_feat=True, sampling_steps=cli.steps,
        device=cli.device, stable_dif_path=cli.stable_dif_path,
        save_path=cli.save_path, style_path=cli.style_path,
        dataset='iam', train_mode='sampling', sampling_mode='single_sampling',
    )


def load_model(args, device_ids):
    character_classes = json.load(open(os.path.join(REPO, 'hebrew/character_classes.json'), encoding='utf-8'))
    vocab_size = len(character_classes)
    tokenizer = CanineTokenizer.from_pretrained("google/canine-c")
    text_encoder = CanineModel.from_pretrained("google/canine-c")
    text_encoder = nn.DataParallel(text_encoder, device_ids=device_ids).to(args.device)

    unet = UNetModel(image_size=args.img_size, in_channels=args.channels, model_channels=args.emb_dim,
                     out_channels=args.channels, num_res_blocks=args.num_res_blocks,
                     attention_resolutions=(1, 1), channel_mult=(1, 1), num_heads=args.num_heads,
                     num_classes=STYLE_CLASSES, context_dim=args.emb_dim, vocab_size=vocab_size,
                     text_encoder=text_encoder, args=args)
    unet = nn.DataParallel(unet, device_ids=device_ids).to(args.device)
    unet.load_state_dict(torch.load(f'{args.save_path}/models/ckpt.pt', map_location=args.device, weights_only=False))
    unet.eval()
    ema_model = copy.deepcopy(unet).eval().requires_grad_(False)
    ema_model.load_state_dict(torch.load(f'{args.save_path}/models/ema_ckpt.pt', map_location=args.device, weights_only=False))
    ema_model.eval()

    vae = AutoencoderKL.from_pretrained(args.stable_dif_path, subfolder="vae")
    vae = nn.DataParallel(vae, device_ids=device_ids).to(args.device)
    vae.requires_grad_(False)
    ddim = DDIMScheduler.from_pretrained(args.stable_dif_path, subfolder="scheduler")

    fe = ImageEncoder(model_name='mobilenetv2_100', num_classes=0, pretrained=True, trainable=True)
    sd = torch.load(args.style_path, map_location=args.device, weights_only=False)
    md = fe.state_dict(); sd = {k: v for k, v in sd.items() if k in md and md[k].shape == v.shape}
    md.update(sd); fe.load_state_dict(md)
    fe = nn.DataParallel(fe, device_ids=device_ids).to(args.device)
    fe.requires_grad_(False); fe.eval()

    diffusion = Diffusion(img_size=args.img_size, args=args)
    transform = transforms.Compose([transforms.ToTensor(),
                                    torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    return diffusion, ema_model, vae, ddim, fe, tokenizer, text_encoder, transform


def to_pil(t):
    """sampling() latent output: [3,64,256] float 0..1 -> PIL RGB."""
    a = (t.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(a)


def ink_hcrop(img, margin=2):
    """Crop horizontally to the ink, keep full height (preserves baseline/descenders)."""
    bbox = ImageOps.invert(img.convert("L")).getbbox()
    if bbox is None:
        return img
    x0, _, x1, _ = bbox
    x0 = max(0, x0 - margin); x1 = min(img.width, x1 + margin)
    return img.crop((x0, 0, x1, img.height))


def main():
    ap = argparse.ArgumentParser(description="Build a Hebrew handwritten character bank")
    ap.add_argument("--variants", type=int, default=12, help="variants per letter")
    ap.add_argument("--style", type=int, default=0, help="writer style id")
    ap.add_argument("--out", default="char_bank", help="output dir")
    ap.add_argument("--save_path", default="./hebrew_poc_model")
    ap.add_argument("--style_path", default="./style_models/iam_style_diffusionpen.pth")
    ap.add_argument("--stable_dif_path", default="./stable-diffusion-v1-5")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--max_batch", type=int, default=6, help="letters generated per forward batch")
    cli = ap.parse_args()
    args = build_args(cli)
    idx = int(''.join(filter(str.isdigit, args.device)) or 0); device_ids = [idx]

    diffusion, ema_model, vae, ddim, fe, tok, te, transform = load_model(args, device_ids)
    print("model loaded; building bank ->", cli.out)

    out = os.path.join(REPO, cli.out)
    os.makedirs(out, exist_ok=True)
    manifest = {}

    for ch in LETTERS:
        cp = f"{ord(ch):04x}"
        cdir = os.path.join(out, cp); os.makedirs(cdir, exist_ok=True)
        files = []
        made = 0
        while made < cli.variants:
            b = min(cli.max_batch, cli.variants - made)
            labels = torch.tensor([cli.style] * b).long().to(args.device)
            imgs = diffusion.sampling(ema_model, vae, n=b, x_text=[ch] * b, labels=labels, args=args,
                                      style_extractor=fe, noise_scheduler=ddim, transform=transform,
                                      character_classes=None, tokenizer=tok, text_encoder=te, run_idx=None)
            for k in range(b):
                crop = ink_hcrop(to_pil(imgs[k]))
                fn = f"{made:02d}.png"; crop.save(os.path.join(cdir, fn))
                files.append(f"{cp}/{fn}"); made += 1
        manifest[ch] = {"cp": cp, "files": files}
        print(f"  {ch} ({cp}): {len(files)} variants")

    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), ensure_ascii=False, indent=1)

    # QC contact sheet: rows = letters, cols = variants (scaled to a fixed cell)
    cw, chh = 80, 64
    ncol = cli.variants
    sheet = Image.new("RGB", (cw * ncol, chh * len(LETTERS)), (245, 245, 245))
    for r, ch in enumerate(LETTERS):
        for c, rel in enumerate(manifest[ch]["files"]):
            im = Image.open(os.path.join(out, rel)).convert("RGB")
            im.thumbnail((cw, chh))
            cell = Image.new("RGB", (cw, chh), (255, 255, 255))
            cell.paste(im, ((cw - im.width) // 2, (chh - im.height) // 2))
            sheet.paste(cell, (c * cw, r * chh))
    sheet.save(os.path.join(out, "_contact_sheet.png"))
    print(f"\nDone. {len(LETTERS)} letters x {cli.variants} variants -> {out}")
    print("QC sheet:", os.path.join(out, "_contact_sheet.png"))


if __name__ == "__main__":
    main()
