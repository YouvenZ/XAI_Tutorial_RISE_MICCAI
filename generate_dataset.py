#!/usr/bin/env python
"""
generate_dataset.py — Realistic Synthetic Medical Imaging Dataset Generator
==========================================================================
Generates three task-specific datasets that mimic real clinical imaging data,
saves them as .npz archives + CSV metadata for direct loading in the tutorial
notebook.

Output directory: data/
  ├── cls_images.npz       CT scans   (N, 1, 128, 128)
  ├── cls_tabular.npz      EHR features (N, 12) + labels (N,)
  ├── cls_metadata.csv     EHR + label table for EDA
  ├── cls_xai_images.npz   XAI subset CT scans
  ├── cls_xai_tabular.npz  XAI subset EHR + labels
  ├── reg_t1.npz           T1 MRI     (N, 1, 128, 128) key='t1'
  ├── reg_t2.npz           T2 MRI     (N, 1, 128, 128) key='t2'
  ├── reg_scores.npz       EDSS scores (N,) key='scores'
  ├── reg_xai_t1.npz       XAI subset T1
  ├── reg_xai_t2.npz       XAI subset T2
  ├── reg_xai_scores.npz   XAI subset scores
  ├── seg_flair.npz        FLAIR MRI  (N, 1, 128, 128) key='flair'
  ├── seg_t1ce.npz         T1ce MRI   (N, 1, 128, 128) key='t1ce'
  ├── seg_masks.npz        Lesion masks (N, 1, 128, 128) key='masks'
  ├── seg_xai_flair.npz    XAI subset FLAIR
  ├── seg_xai_t1ce.npz     XAI subset T1ce
  └── seg_xai_masks.npz    XAI subset masks

Usage:
    python generate_dataset.py                # defaults: 300 samples, seed=42
    python generate_dataset.py --n 500 --seed 0 --xai_n 30 --xai_seed 999

Author: Rachid ZEGHLACHE · AI Researcher
"""

import argparse
import os
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

# ─────────────────────────────── Configuration ────────────────────────────────

IMG_SIZE = 224

EHR_FEATURE_NAMES = [
    "Age", "PackYears", "SUVmax",
    "NoduleDiam_mm", "SpiculationIdx", "PleuraTether",
    "FEV1_pct", "BMI", "CRP_mgL",
    "FamilyHx", "SmokingStatus", "Gender",
]

# ──────────────────────────── Tissue & Texture Helpers ────────────────────────


def _smooth_noise(rng, shape, scale=0.04, sigma=2.0):
    """Low-frequency Perlin-like noise via blurred random field."""
    raw = rng.normal(0, scale, shape).astype(np.float32)
    return gaussian_filter(raw, sigma=sigma)


def _circular_mask(img_size, cx, cy, r):
    y, x = np.ogrid[:img_size, :img_size]
    return ((x - cx) ** 2 + (y - cy) ** 2) <= r ** 2


def _ellipse_mask(img_size, cx, cy, rx, ry, angle_deg=0):
    """Rotated ellipse mask."""
    y, x = np.ogrid[:img_size, :img_size]
    cos_a = np.cos(np.radians(angle_deg))
    sin_a = np.sin(np.radians(angle_deg))
    xr = cos_a * (x - cx) + sin_a * (y - cy)
    yr = -sin_a * (x - cx) + cos_a * (y - cy)
    return (xr ** 2 / rx ** 2 + yr ** 2 / ry ** 2) <= 1.0


# ──────────────────────────── Task A — CT + EHR ──────────────────────────────


def _generate_ct_background(rng, img_size):
    img = np.zeros((img_size, img_size), dtype=np.float32)
    cx, cy = img_size // 2, img_size // 2
    r_outer = int(img_size * 0.46)
    r_lung = int(img_size * 0.38)
    r_media = int(img_size * 0.18)

    body_mask = _circular_mask(img_size, cx, cy, r_outer)
    img[body_mask] = 0.45
    bone_ring = body_mask & ~_circular_mask(img_size, cx, cy, r_outer - 4)
    img[bone_ring] = 0.80

    lung_mask = _circular_mask(img_size, cx, cy, r_lung)
    img[lung_mask] = 0.12

    media_mask = _circular_mask(img_size, cx, cy, r_media)
    img[media_mask] = 0.50

    for _ in range(rng.integers(4, 8)):
        vx = int(cx + rng.uniform(-r_lung * 0.6, r_lung * 0.6))
        vy = int(cy + rng.uniform(-r_lung * 0.6, r_lung * 0.6))
        vr = rng.integers(2, 5)
        if _circular_mask(img_size, cx, cy, r_lung)[vy, vx]:
            vm = _circular_mask(img_size, vx, vy, vr)
            img[vm] = rng.uniform(0.55, 0.70)

    img += _smooth_noise(rng, (img_size, img_size), scale=0.018, sigma=1.5)
    img += _smooth_noise(rng, (img_size, img_size), scale=0.010, sigma=4.0)
    return np.clip(img, 0.0, 1.0), lung_mask, cx, cy, r_lung


def generate_cls_sample(label, img_size=IMG_SIZE, seed=None):
    rng = np.random.default_rng(seed)
    img, lung_mask, cx, cy, r_lung = _generate_ct_background(rng, img_size)

    offset_x = -int(r_lung * 0.40) if label == 0 else int(r_lung * 0.40)
    nx = cx + offset_x + rng.integers(-6, 7)
    ny = cy + rng.integers(-10, 11)
    nx = int(np.clip(nx, cx - r_lung + 8, cx + r_lung - 8))
    ny = int(np.clip(ny, cy - r_lung + 8, cy + r_lung - 8))

    nod_r = rng.integers(4, 9) if label == 0 else rng.integers(6, 12)
    core = _circular_mask(img_size, nx, ny, nod_r)
    img[core] = rng.uniform(0.55, 0.68) if label == 0 else rng.uniform(0.62, 0.76)

    if label == 0:
        halo = _circular_mask(img_size, nx, ny, nod_r + 3) & ~core
        img[halo] = rng.uniform(0.25, 0.33)
    else:
        n_spic = rng.integers(5, 10)
        for s in range(n_spic):
            angle = s * 2 * np.pi / n_spic + rng.uniform(-0.2, 0.2)
            length = nod_r + rng.integers(4, 9)
            for t in np.linspace(nod_r, length, 20):
                px = int(nx + t * np.cos(angle))
                py = int(ny + t * np.sin(angle))
                if 0 <= px < img_size and 0 <= py < img_size:
                    img[py, px] = rng.uniform(0.30, 0.42)

    img += _smooth_noise(rng, (img_size, img_size), scale=0.012, sigma=0.6)
    img = np.clip(img, 0.0, 1.0)

    # EHR features
    if label == 0:
        age         = float(np.clip(rng.normal(55, 8), 30, 85))
        pack_years  = float(np.clip(rng.normal(20, 10), 0, 80))
        suv_max     = float(np.clip(rng.normal(2.5, 0.8), 0.5, 8))
        nod_diam    = float(np.clip(rng.normal(7.0, 2.5), 3, 20))
        spiculation = float(np.clip(rng.beta(1.5, 7), 0, 1))
        pleura      = float(rng.binomial(1, 0.10))
        fev1        = float(np.clip(rng.normal(82, 12), 40, 110))
        bmi         = float(np.clip(rng.normal(26, 4), 16, 40))
        crp         = float(np.clip(rng.exponential(3), 0, 30))
        family_hx   = float(rng.binomial(1, 0.15))
        smoking     = float(rng.choice([0, 1, 2], p=[0.35, 0.45, 0.20]))
        gender      = float(rng.binomial(1, 0.48))
    else:
        age         = float(np.clip(rng.normal(65, 8), 35, 85))
        pack_years  = float(np.clip(rng.normal(40, 12), 0, 80))
        suv_max     = float(np.clip(rng.normal(6.5, 1.5), 1.5, 15))
        nod_diam    = float(np.clip(rng.normal(15.0, 5.0), 5, 40))
        spiculation = float(np.clip(rng.beta(5, 2), 0, 1))
        pleura      = float(rng.binomial(1, 0.40))
        fev1        = float(np.clip(rng.normal(68, 14), 30, 100))
        bmi         = float(np.clip(rng.normal(24, 4), 15, 38))
        crp         = float(np.clip(rng.exponential(8), 0, 60))
        family_hx   = float(rng.binomial(1, 0.30))
        smoking     = float(rng.choice([0, 1, 2], p=[0.10, 0.40, 0.50]))
        gender      = float(rng.binomial(1, 0.55))

    tab = np.array(
        [age, pack_years, suv_max, nod_diam, spiculation,
         pleura, fev1, bmi, crp, family_hx, smoking, gender],
        dtype=np.float32,
    )
    return img, tab, label


# ──────────────────────────── Task B — T1 + T2 MRI ──────────────────────────


def _generate_mri_brain_background(rng, img_size, t1_t2="t1"):
    cx, cy = img_size // 2, img_size // 2
    r_brain = int(img_size * 0.42)
    r_ventricle = int(img_size * 0.08)

    label_map = np.zeros((img_size, img_size), dtype=np.float32)
    brain_mask = _circular_mask(img_size, cx, cy, r_brain)
    label_map[brain_mask] = 1.0
    wm_mask = _circular_mask(img_size, cx, cy, int(r_brain * 0.70))
    label_map[wm_mask] = 2.0

    for vox, voy in [(-int(r_brain * 0.15), 0), (int(r_brain * 0.15), 0)]:
        vm = _ellipse_mask(img_size, cx + vox, cy + voy,
                           int(r_brain * 0.10), int(r_brain * 0.16))
        label_map[vm] = 3.0

    if t1_t2 == "t1":
        intensities = {0: 0.0, 1: 0.55, 2: 0.78, 3: 0.15}
    else:
        intensities = {0: 0.0, 1: 0.60, 2: 0.45, 3: 0.92}

    img = np.vectorize(intensities.get)(label_map.astype(int)).astype(np.float32)
    img = gaussian_filter(img, sigma=1.2)

    gm_region = (label_map == 1)
    gyri_noise = _smooth_noise(rng, (img_size, img_size), scale=0.045, sigma=1.8)
    img += gyri_noise * gm_region.astype(np.float32)
    img += _smooth_noise(rng, (img_size, img_size), scale=0.015, sigma=0.8)
    return np.clip(img, 0.0, 1.0), brain_mask, wm_mask, cx, cy, r_brain, r_ventricle


def generate_reg_sample(score, img_size=IMG_SIZE, seed=None):
    rng = np.random.default_rng(seed)
    t1_bg, brain_mask, wm_mask, cx, cy, rb, rv = _generate_mri_brain_background(
        rng, img_size, t1_t2="t1"
    )
    t2_bg, *_ = _generate_mri_brain_background(rng, img_size, t1_t2="t2")

    n_t1_lesions = 1 + int(score * 4)
    for _ in range(n_t1_lesions):
        lx = int(cx + rng.uniform(-rb * 0.25, rb * 0.25))
        ly = int(cy - rng.uniform(rv, rb * 0.45))
        lr = rng.integers(3, max(4, int(4 + score * 6)))
        t1_bg[_circular_mask(img_size, lx, ly, lr)] = rng.uniform(0.10, 0.22)

    n_t2_lesions = 1 + int(score * 5)
    for _ in range(n_t2_lesions):
        lx = int(cx + rng.uniform(-rb * 0.30, rb * 0.30))
        ly = int(cy + rng.uniform(rv, rb * 0.45))
        lr = rng.integers(3, max(4, int(4 + score * 7)))
        t2_bg[_circular_mask(img_size, lx, ly, lr)] = rng.uniform(0.75, 0.92)

    return np.clip(t1_bg, 0.0, 1.0), np.clip(t2_bg, 0.0, 1.0), score


# ──────────────────────────── Task C — FLAIR + T1ce ──────────────────────────


def generate_seg_sample(img_size=IMG_SIZE, seed=None):
    rng = np.random.default_rng(seed)

    flair_bg, brain_mask, wm_mask, cx, cy, rb, rv = _generate_mri_brain_background(
        rng, img_size, t1_t2="t2"
    )
    t1ce_bg, *_ = _generate_mri_brain_background(rng, img_size, t1_t2="t1")

    mask = np.zeros((img_size, img_size), dtype=np.float32)

    margin = int(rb * 0.30)
    cx_les = int(np.clip(cx + rng.uniform(-rb * 0.38, rb * 0.38),
                         cx - rb + margin, cx + rb - margin))
    cy_les = int(np.clip(cy + rng.uniform(-rb * 0.38, rb * 0.38),
                         cy - rb + margin, cy + rb - margin))

    r_edema = rng.integers(12, 22)
    r_rim = int(r_edema * rng.uniform(0.55, 0.72))
    r_necrosis = int(r_rim * rng.uniform(0.45, 0.65))
    angle = rng.uniform(0, 180)
    ry_factor = rng.uniform(0.65, 1.0)

    edema_mask = _ellipse_mask(img_size, cx_les, cy_les, r_edema,
                               int(r_edema * ry_factor), angle)
    rim_mask = _ellipse_mask(img_size, cx_les, cy_les, r_rim,
                             int(r_rim * ry_factor), angle)
    necrosis_mask = _ellipse_mask(img_size, cx_les, cy_les, r_necrosis,
                                  int(r_necrosis * ry_factor), angle)
    enhancing_rim = rim_mask & ~necrosis_mask
    pure_edema = edema_mask & ~rim_mask

    edema_mask &= brain_mask
    enhancing_rim &= brain_mask
    necrosis_mask &= brain_mask
    pure_edema &= brain_mask

    flair_bg[edema_mask] = np.clip(rng.normal(0.82, 0.04, edema_mask.sum()), 0.72, 0.95)
    flair_bg[enhancing_rim] = np.clip(rng.normal(0.88, 0.03, enhancing_rim.sum()), 0.78, 0.96)
    flair_bg[necrosis_mask] = np.clip(rng.normal(0.50, 0.05, necrosis_mask.sum()), 0.38, 0.65)

    t1ce_bg[pure_edema] = np.clip(rng.normal(0.50, 0.05, pure_edema.sum()), 0.38, 0.62)
    t1ce_bg[enhancing_rim] = np.clip(rng.normal(0.85, 0.04, enhancing_rim.sum()), 0.74, 0.96)
    t1ce_bg[necrosis_mask] = np.clip(rng.normal(0.18, 0.05, necrosis_mask.sum()), 0.08, 0.32)

    mask[edema_mask] = 1.0
    mask[enhancing_rim] = 1.0
    mask[necrosis_mask] = 1.0

    return np.clip(flair_bg, 0.0, 1.0), np.clip(t1ce_bg, 0.0, 1.0), mask


# ──────────────────────────── Main Generation Logic ──────────────────────────


def generate_all(n_samples, seed, xai_n, xai_seed, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # ── Task A: Classification ─────────────────────────────────────────────
    print(f"[Task A] Generating {n_samples} CT + EHR classification samples …")
    cls_imgs, cls_tabs, cls_labels = [], [], []
    meta_rows = []
    for i in range(n_samples):
        lbl = i % 2
        img, tab, _ = generate_cls_sample(lbl, img_size=IMG_SIZE, seed=seed + i)
        cls_imgs.append(img[np.newaxis, :, :])      # (1, H, W)
        cls_tabs.append(tab)
        cls_labels.append(lbl)
        row = dict(zip(EHR_FEATURE_NAMES, tab))
        row["Label"] = lbl
        row["LabelName"] = "Malignant" if lbl == 1 else "Benign"
        meta_rows.append(row)

    np.savez_compressed(os.path.join(out_dir, "cls_images.npz"),
                        images=np.stack(cls_imgs).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, "cls_tabular.npz"),
                        tabular=np.stack(cls_tabs).astype(np.float32),
                        labels=np.array(cls_labels, dtype=np.int64))
    pd.DataFrame(meta_rows).to_csv(os.path.join(out_dir, "cls_metadata.csv"), index=False)
    print(f"  ✓ Saved cls_images.npz, cls_tabular.npz, cls_metadata.csv")

    # ── Task A XAI subset ──────────────────────────────────────────────────
    print(f"[Task A] Generating {xai_n} XAI samples …")
    xai_imgs, xai_tabs, xai_labels = [], [], []
    for i in range(xai_n):
        lbl = i % 2
        img, tab, _ = generate_cls_sample(lbl, img_size=IMG_SIZE, seed=xai_seed + i)
        xai_imgs.append(img[np.newaxis, :, :])
        xai_tabs.append(tab)
        xai_labels.append(lbl)
    np.savez_compressed(os.path.join(out_dir, "cls_xai_images.npz"),
                        images=np.stack(xai_imgs).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, "cls_xai_tabular.npz"),
                        tabular=np.stack(xai_tabs).astype(np.float32),
                        labels=np.array(xai_labels, dtype=np.int64))
    print(f"  ✓ Saved cls_xai_images.npz, cls_xai_tabular.npz")

    # ── Task B: Regression ─────────────────────────────────────────────────
    print(f"[Task B] Generating {n_samples} T1 + T2 regression samples …")
    scores = rng.beta(2, 5, n_samples).astype(np.float32)
    reg_t1, reg_t2 = [], []
    for i, s in enumerate(scores):
        t1, t2, _ = generate_reg_sample(float(s), img_size=IMG_SIZE, seed=seed + i)
        reg_t1.append(t1[np.newaxis, :, :])
        reg_t2.append(t2[np.newaxis, :, :])

    np.savez_compressed(os.path.join(out_dir, "reg_t1.npz"),
                        t1=np.stack(reg_t1).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, "reg_t2.npz"),
                        t2=np.stack(reg_t2).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, "reg_scores.npz"),
                        scores=scores)
    print(f"  ✓ Saved reg_t1.npz, reg_t2.npz, reg_scores.npz")

    # ── Task B XAI subset ──────────────────────────────────────────────────
    print(f"[Task B] Generating {xai_n} XAI samples …")
    xai_rng = np.random.default_rng(xai_seed)
    xai_scores = xai_rng.beta(2, 5, xai_n).astype(np.float32)
    xai_t1, xai_t2 = [], []
    for i, s in enumerate(xai_scores):
        t1, t2, _ = generate_reg_sample(float(s), img_size=IMG_SIZE, seed=xai_seed + i)
        xai_t1.append(t1[np.newaxis, :, :])
        xai_t2.append(t2[np.newaxis, :, :])
    np.savez_compressed(os.path.join(out_dir, "reg_xai_t1.npz"),
                        t1=np.stack(xai_t1).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, "reg_xai_t2.npz"),
                        t2=np.stack(xai_t2).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, "reg_xai_scores.npz"),
                        scores=xai_scores)
    print(f"  ✓ Saved reg_xai_t1.npz, reg_xai_t2.npz, reg_xai_scores.npz")

    # ── Task C: Segmentation ──────────────────────────────────────────────
    print(f"[Task C] Generating {n_samples} FLAIR + T1ce + mask samples …")
    seg_f, seg_t, seg_m = [], [], []
    for i in range(n_samples):
        flair, t1ce, msk = generate_seg_sample(img_size=IMG_SIZE, seed=seed + i)
        seg_f.append(flair[np.newaxis, :, :])
        seg_t.append(t1ce[np.newaxis, :, :])
        seg_m.append(msk[np.newaxis, :, :])

    np.savez_compressed(os.path.join(out_dir, "seg_flair.npz"),
                        flair=np.stack(seg_f).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, "seg_t1ce.npz"),
                        t1ce=np.stack(seg_t).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, "seg_masks.npz"),
                        masks=np.stack(seg_m).astype(np.float32))
    print(f"  ✓ Saved seg_flair.npz, seg_t1ce.npz, seg_masks.npz")

    # ── Task C XAI subset ──────────────────────────────────────────────────
    print(f"[Task C] Generating {xai_n} XAI samples …")
    xai_f, xai_t, xai_m = [], [], []
    for i in range(xai_n):
        flair, t1ce, msk = generate_seg_sample(img_size=IMG_SIZE, seed=xai_seed + i)
        xai_f.append(flair[np.newaxis, :, :])
        xai_t.append(t1ce[np.newaxis, :, :])
        xai_m.append(msk[np.newaxis, :, :])
    np.savez_compressed(os.path.join(out_dir, "seg_xai_flair.npz"),
                        flair=np.stack(xai_f).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, "seg_xai_t1ce.npz"),
                        t1ce=np.stack(xai_t).astype(np.float32))
    np.savez_compressed(os.path.join(out_dir, "seg_xai_masks.npz"),
                        masks=np.stack(xai_m).astype(np.float32))
    print(f"  ✓ Saved seg_xai_flair.npz, seg_xai_t1ce.npz, seg_xai_masks.npz")

    # ── Summary ────────────────────────────────────────────────────────────
    total_files = len(os.listdir(out_dir))
    total_bytes = sum(
        os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir)
    )
    print(f"\n{'=' * 60}")
    print(f"Dataset generation complete!")
    print(f"  Output: {os.path.abspath(out_dir)}")
    print(f"  Files:  {total_files}")
    print(f"  Size:   {total_bytes / 1024 / 1024:.1f} MB")
    print(f"  Config: n={n_samples}, img_size={IMG_SIZE}, "
          f"seed={seed}, xai_n={xai_n}, xai_seed={xai_seed}")
    print(f"{'=' * 60}")


# ──────────────────────────── Entry Point ────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate realistic synthetic medical imaging data"
    )
    parser.add_argument("--n", type=int, default=1000,
                        help="Number of training samples per task (default: 300)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--xai_n", type=int, default=100,
                        help="Number of XAI evaluation samples per task (default: 30)")
    parser.add_argument("--xai_seed", type=int, default=999,
                        help="Random seed for XAI subset (default: 999)")
    parser.add_argument("--out_dir", type=str, default="data",
                        help="Output directory (default: data)")
    args = parser.parse_args()

    generate_all(
        n_samples=args.n,
        seed=args.seed,
        xai_n=args.xai_n,
        xai_seed=args.xai_seed,
        out_dir=args.out_dir,
    )
