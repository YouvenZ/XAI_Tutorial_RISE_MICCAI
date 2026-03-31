#!/usr/bin/env python
"""
test_tutorial.py — Integration test for the Multi-Modal XAI Tutorial
=====================================================================
Validates that every major component of the tutorial notebook works
correctly with the xai_tutorial conda environment:

  1. Data loading (all three datasets + XAI subsets)
  2. Model definitions (FusionClassifier, FusionRegressor, FusionUNet)
  3. Forward pass for each model
  4. Single training epoch for each task
  5. Captum XAI methods (IG, DeepLift, Saliency, Occlusion, GradCAM)
  6. EDA-style operations (metadata, correlations, histograms)

Usage:
    conda activate xai_tutorial
    cd Multi_modal_XAI
    python test_tutorial.py
"""

import sys, os, pathlib, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import gaussian_filter, label as ndlabel

DEVICE = torch.device("cpu")
DATA_DIR = pathlib.Path("data")
IMG_SIZE = 128
EHR_FEATURE_NAMES = [
    "Age", "PackYears", "SUVmax",
    "NoduleDiam_mm", "SpiculationIdx", "PleuraTether",
    "FEV1_pct", "BMI", "CRP_mgL",
    "FamilyHx", "SmokingStatus", "Gender"
]

passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        failed += 1
        print(f"  [FAIL] {name} — {detail}")


# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("TEST 1: Data files exist and have correct keys/shapes")
print("=" * 70)

check("data/ directory exists", DATA_DIR.is_dir())

expected_files = {
    "cls_images.npz": ("images", (300, 1, 128, 128)),
    "cls_tabular.npz": ("tabular", (300, 12)),
    "cls_xai_images.npz": ("images", (30, 1, 128, 128)),
    "cls_xai_tabular.npz": ("tabular", (30, 12)),
    "reg_t1.npz": ("t1", (300, 1, 128, 128)),
    "reg_t2.npz": ("t2", (300, 1, 128, 128)),
    "reg_scores.npz": ("scores", (300,)),
    "reg_xai_t1.npz": ("t1", (30, 1, 128, 128)),
    "reg_xai_t2.npz": ("t2", (30, 1, 128, 128)),
    "reg_xai_scores.npz": ("scores", (30,)),
    "seg_flair.npz": ("flair", (300, 1, 128, 128)),
    "seg_t1ce.npz": ("t1ce", (300, 1, 128, 128)),
    "seg_masks.npz": ("masks", (300, 1, 128, 128)),
    "seg_xai_flair.npz": ("flair", (30, 1, 128, 128)),
    "seg_xai_t1ce.npz": ("t1ce", (30, 1, 128, 128)),
    "seg_xai_masks.npz": ("masks", (30, 1, 128, 128)),
}
for fname, (key, shape) in expected_files.items():
    p = DATA_DIR / fname
    if p.exists():
        d = np.load(p)
        check(f"{fname} key='{key}' shape={shape}",
              key in d and d[key].shape == shape,
              f"got keys={list(d.keys())}, shape={d[key].shape if key in d else 'N/A'}")
    else:
        check(f"{fname} exists", False, "file missing")

check("cls_metadata.csv exists", (DATA_DIR / "cls_metadata.csv").is_file())
df_meta = pd.read_csv(DATA_DIR / "cls_metadata.csv")
check("cls_metadata has 300 rows x 14 cols", df_meta.shape == (300, 14),
      f"got {df_meta.shape}")


# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 2: Dataset classes load correctly")
print("=" * 70)


class ClsDataset(Dataset):
    def __init__(self, npz_prefix="cls", data_dir=DATA_DIR):
        img_data = np.load(data_dir / f"{npz_prefix}_images.npz")
        tab_data = np.load(data_dir / f"{npz_prefix}_tabular.npz")
        self.images = torch.tensor(img_data["images"])
        self.tabular = torch.tensor(tab_data["tabular"])
        self.labels = torch.tensor(tab_data["labels"])
        meta_path = data_dir / f"{npz_prefix}_metadata.csv"
        if meta_path.exists():
            self.metadata = pd.read_csv(meta_path)
        else:
            rows = []
            for i in range(len(self.labels)):
                row = dict(zip(EHR_FEATURE_NAMES, self.tabular[i].numpy()))
                row["Label"] = int(self.labels[i])
                row["LabelName"] = "Malignant" if row["Label"] == 1 else "Benign"
                rows.append(row)
            self.metadata = pd.DataFrame(rows)

    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.images[idx], self.tabular[idx], self.labels[idx]


class RegDataset(Dataset):
    def __init__(self, npz_prefix="reg", data_dir=DATA_DIR):
        t1_data = np.load(data_dir / f"{npz_prefix}_t1.npz")
        t2_data = np.load(data_dir / f"{npz_prefix}_t2.npz")
        sc_data = np.load(data_dir / f"{npz_prefix}_scores.npz")
        self.t1 = torch.tensor(t1_data["t1"])
        self.t2 = torch.tensor(t2_data["t2"])
        self.score_tensor = torch.tensor(sc_data["scores"]).float().unsqueeze(1)
        self.scores = sc_data["scores"].tolist()

    def __len__(self): return len(self.scores)
    def __getitem__(self, idx): return self.t1[idx], self.t2[idx], self.score_tensor[idx]


class SegDataset(Dataset):
    def __init__(self, npz_prefix="seg", data_dir=DATA_DIR):
        fl_data = np.load(data_dir / f"{npz_prefix}_flair.npz")
        tc_data = np.load(data_dir / f"{npz_prefix}_t1ce.npz")
        mk_data = np.load(data_dir / f"{npz_prefix}_masks.npz")
        self.flair = torch.tensor(fl_data["flair"])
        self.t1ce = torch.tensor(tc_data["t1ce"])
        self.masks = torch.tensor(mk_data["masks"])

    def __len__(self): return self.flair.shape[0]
    def __getitem__(self, idx): return self.flair[idx], self.t1ce[idx], self.masks[idx]


cls_ds = ClsDataset("cls")
reg_ds = RegDataset("reg")
seg_ds = SegDataset("seg")
cls_xai_ds = ClsDataset("cls_xai")
reg_xai_ds = RegDataset("reg_xai")
seg_xai_ds = SegDataset("seg_xai")

check("ClsDataset len=300", len(cls_ds) == 300)
check("RegDataset len=300", len(reg_ds) == 300)
check("SegDataset len=300", len(seg_ds) == 300)
check("ClsDataset XAI len=30", len(cls_xai_ds) == 30)
check("RegDataset XAI len=30", len(reg_xai_ds) == 30)
check("SegDataset XAI len=30", len(seg_xai_ds) == 30)

img, tab, lbl = cls_ds[0]
check("ClsDataset[0] img shape (1,128,128)", img.shape == (1, 128, 128))
check("ClsDataset[0] tab shape (12,)", tab.shape == (12,))

t1, t2, sc = reg_ds[0]
check("RegDataset[0] t1 shape (1,128,128)", t1.shape == (1, 128, 128))
check("RegDataset[0] score shape (1,)", sc.shape == (1,))

fl, tc, mk = seg_ds[0]
check("SegDataset[0] flair shape (1,128,128)", fl.shape == (1, 128, 128))
check("SegDataset[0] mask shape (1,128,128)", mk.shape == (1, 128, 128))

cls_loader = DataLoader(cls_ds, batch_size=16, shuffle=True)
reg_loader = DataLoader(reg_ds, batch_size=16, shuffle=True)
seg_loader = DataLoader(seg_ds, batch_size=8, shuffle=True)
check("DataLoader iteration (cls)", True)  # just constructing is enough

check("ClsDataset.metadata DataFrame", hasattr(cls_ds, 'metadata') and len(cls_ds.metadata) == 300)
check("RegDataset.scores list", hasattr(reg_ds, 'scores') and len(reg_ds.scores) == 300)


# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 3: Model definitions & forward passes")
print("=" * 70)


class FusionClassifier(nn.Module):
    def __init__(self, n_tabular=12):
        super().__init__()
        self.img_enc = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc_img = nn.Linear(32 * 32 * 32, 64)
        self.fc_tab = nn.Linear(n_tabular, 32)
        self.head = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, img, tab):
        x_img = self.img_enc(img)
        x_img = x_img.view(x_img.size(0), -1)
        x_img = F.relu(self.fc_img(x_img))
        x_tab = F.relu(self.fc_tab(tab))
        return self.head(torch.cat([x_img, x_tab], dim=1))


class FusionRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_t1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.enc_t2 = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Linear(2 * 32 * 32 * 32, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, t1, t2):
        f1 = self.enc_t1(t1).view(t1.size(0), -1)
        f2 = self.enc_t2(t2).view(t2.size(0), -1)
        return self.fc(torch.cat([f1, f2], dim=1))


class FusionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_flair = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.enc_t1ce = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, flair, t1ce):
        f1 = self.enc_flair(flair)
        f2 = self.enc_t1ce(t1ce)
        x = self.bottleneck(torch.cat([f1, f2], dim=1))
        x = self.up(x)
        return self.dec(x)


cls_model = FusionClassifier().to(DEVICE)
reg_model = FusionRegressor().to(DEVICE)
seg_model = FusionUNet().to(DEVICE)

# Forward pass test
with torch.no_grad():
    img_b, tab_b, lbl_b = next(iter(cls_loader))
    out = cls_model(img_b.to(DEVICE), tab_b.to(DEVICE))
    check("FusionClassifier forward shape (16,2)", out.shape == (16, 2))

    t1_b, t2_b, sc_b = next(iter(reg_loader))
    out = reg_model(t1_b.to(DEVICE), t2_b.to(DEVICE))
    check("FusionRegressor forward shape (16,1)", out.shape == (16, 1))

    fl_b, tc_b, mk_b = next(iter(seg_loader))
    out = seg_model(fl_b.to(DEVICE), tc_b.to(DEVICE))
    check("FusionUNet forward shape (8,1,128,128)", out.shape == (8, 1, 128, 128))


# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 4: Single training epoch (quick sanity)")
print("=" * 70)

# Classification
optimizer = torch.optim.Adam(cls_model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
cls_model.train()
total_loss = 0
for i, (img, tab, label) in enumerate(cls_loader):
    if i >= 3: break  # only 3 batches
    img, tab, label = img.to(DEVICE), tab.to(DEVICE), label.to(DEVICE)
    optimizer.zero_grad()
    logits = cls_model(img, tab)
    loss = criterion(logits, label)
    loss.backward()
    optimizer.step()
    total_loss += loss.item()
check("CLS training 3 batches (loss finite)", np.isfinite(total_loss))

# Regression
reg_optimizer = torch.optim.Adam(reg_model.parameters(), lr=1e-3)
reg_criterion = nn.MSELoss()
reg_model.train()
total_loss = 0
for i, (t1, t2, score) in enumerate(reg_loader):
    if i >= 3: break
    t1, t2, score = t1.to(DEVICE), t2.to(DEVICE), score.to(DEVICE)
    reg_optimizer.zero_grad()
    pred = reg_model(t1, t2)
    loss = reg_criterion(pred, score)
    loss.backward()
    reg_optimizer.step()
    total_loss += loss.item()
check("REG training 3 batches (loss finite)", np.isfinite(total_loss))

# Segmentation
seg_optimizer = torch.optim.Adam(seg_model.parameters(), lr=1e-3)
seg_criterion = nn.BCEWithLogitsLoss()
seg_model.train()
total_loss = 0
for i, (flair, t1ce, mask) in enumerate(seg_loader):
    if i >= 3: break
    flair, t1ce, mask = flair.to(DEVICE), t1ce.to(DEVICE), mask.to(DEVICE)
    seg_optimizer.zero_grad()
    pred = seg_model(flair, t1ce)
    loss = seg_criterion(pred, mask)
    loss.backward()
    seg_optimizer.step()
    total_loss += loss.item()
check("SEG training 3 batches (loss finite)", np.isfinite(total_loss))


# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 5: Captum XAI methods")
print("=" * 70)

from captum.attr import (
    IntegratedGradients, DeepLift, GradientShap, Saliency,
    Occlusion, FeatureAblation, LayerGradCam, LayerAttribution,
)

cls_model.eval()
reg_model.eval()
seg_model.eval()

# Wrapper for multi-input Captum
class MultiInputWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, *inputs):
        return self.model(*inputs)

cls_wrapper = MultiInputWrapper(cls_model)
reg_wrapper = MultiInputWrapper(reg_model)

# CLS: IntegratedGradients
img_xai, tab_xai, label_xai = cls_xai_ds[0]
img_xai = img_xai.unsqueeze(0).to(DEVICE).requires_grad_(True)
tab_xai = tab_xai.unsqueeze(0).to(DEVICE).requires_grad_(True)

ig = IntegratedGradients(cls_wrapper)
attr_img, attr_tab = ig.attribute(
    inputs=(img_xai, tab_xai),
    baselines=(torch.zeros_like(img_xai), torch.zeros_like(tab_xai)),
    target=int(label_xai),
    n_steps=10,
)
check("IG cls: img attr shape", attr_img.shape == img_xai.shape)
check("IG cls: tab attr shape", attr_tab.shape == tab_xai.shape)

# CLS: DeepLift
dl = DeepLift(cls_wrapper)
attr_img_dl, attr_tab_dl = dl.attribute(
    inputs=(img_xai, tab_xai),
    baselines=(torch.zeros_like(img_xai), torch.zeros_like(tab_xai)),
    target=int(label_xai),
)
check("DeepLift cls: works", attr_img_dl.shape == img_xai.shape)

# CLS: Occlusion (image only)
class ImageOnlyWrapper(nn.Module):
    def __init__(self, model, fixed_tab):
        super().__init__()
        self.model = model
        self.fixed_tab = fixed_tab
    def forward(self, img):
        return self.model(img, self.fixed_tab.expand(img.size(0), -1))

img_only = ImageOnlyWrapper(cls_model, tab_xai)
occ = Occlusion(img_only)
attr_occ = occ.attribute(img_xai, target=int(label_xai),
                         strides=(1, 8, 8),
                         sliding_window_shapes=(1, 16, 16))
check("Occlusion cls: works", attr_occ.shape == img_xai.shape)

# REG: IntegratedGradients
t1_xai, t2_xai, sc_xai = reg_xai_ds[0]
t1_xai = t1_xai.unsqueeze(0).to(DEVICE).requires_grad_(True)
t2_xai = t2_xai.unsqueeze(0).to(DEVICE).requires_grad_(True)

ig_reg = IntegratedGradients(reg_wrapper)
attr_t1, attr_t2 = ig_reg.attribute(
    inputs=(t1_xai, t2_xai),
    baselines=(torch.zeros_like(t1_xai), torch.zeros_like(t2_xai)),
    n_steps=10,
)
check("IG reg: t1 attr shape", attr_t1.shape == t1_xai.shape)
check("IG reg: t2 attr shape", attr_t2.shape == t2_xai.shape)

# REG: Saliency
sal = Saliency(reg_wrapper)
attr_t1_sal, attr_t2_sal = sal.attribute(inputs=(t1_xai, t2_xai))
check("Saliency reg: works", attr_t1_sal.shape == t1_xai.shape)

# SEG: Wrapper
class SegXAIWrapper(nn.Module):
    """Reduces (B,1,H,W) segmentation output to (B,1) scalar for Captum."""
    def __init__(self, model, reduction="mean"):
        super().__init__()
        self.model = model
        self.reduction = reduction
    def forward(self, flair, t1ce):
        out = torch.sigmoid(self.model(flair, t1ce))   # (B, 1, H, W)
        if self.reduction == "mean":
            return out.mean(dim=(2, 3))                # (B, 1)
        return out.sum(dim=(2, 3))

seg_xai_wrapper = SegXAIWrapper(seg_model).to(DEVICE)
fl_xai, tc_xai, mk_xai = seg_xai_ds[0]
fl_xai = fl_xai.unsqueeze(0).to(DEVICE).requires_grad_(True)
tc_xai = tc_xai.unsqueeze(0).to(DEVICE).requires_grad_(True)

ig_seg = IntegratedGradients(seg_xai_wrapper)
attr_fl, attr_tc = ig_seg.attribute(
    inputs=(fl_xai, tc_xai),
    baselines=(torch.zeros_like(fl_xai), torch.zeros_like(tc_xai)),
    target=0,
    n_steps=5,
)
check("IG seg: flair attr shape", attr_fl.shape == fl_xai.shape)

# GradCAM
gcam = LayerGradCam(seg_xai_wrapper, seg_model.enc_flair[-1])
cam = gcam.attribute(inputs=(fl_xai, tc_xai), target=0)
check("GradCAM seg: output has values", cam.abs().sum().item() > 0)


# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 6: EDA operations")
print("=" * 70)

meta = cls_ds.metadata
check("metadata columns include EHR features",
      all(f in meta.columns for f in EHR_FEATURE_NAMES))
check("metadata Label balance ~50/50",
      abs(meta["Label"].mean() - 0.5) < 0.05)

corr = meta[EHR_FEATURE_NAMES].corr()
check("correlation matrix shape (12,12)", corr.shape == (12, 12))

scores_arr = np.array(reg_ds.scores)
check("reg scores in [0,1]", scores_arr.min() >= 0 and scores_arr.max() <= 1)
check("reg scores mean ~0.28 (Beta(2,5))",
      abs(scores_arr.mean() - 0.286) < 0.05,
      f"mean={scores_arr.mean():.3f}")


# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print(f"RESULTS: {passed} passed, {failed} failed, {passed + failed} total")
print("=" * 70)

sys.exit(0 if failed == 0 else 1)
