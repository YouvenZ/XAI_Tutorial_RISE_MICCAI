"""
xai_utils.py — Shared utilities for the Multi-Modal XAI tutorial.

Contains:
  - normalize_attr          : normalize attribution tensors to [0,1]
  - plot_img_attr           : 3-panel (input | attribution | overlay) with colorbars
  - plot_tabular_attr       : horizontal bar chart for tabular attributions
  - plot_modality_importance: pie chart of per-modality importance
  - overlay_attribution     : single-panel overlay with colorbar
  - plot_dual_attr          : two-modality 2×3 panel with colorbars
  - MultiInputWrapper       : Captum-compatible wrapper for dual-input models
  - SegReductionWrapper     : collapses (B,1,H,W)→(B,1) for segmentation XAI
  - EHR_FEATURE_NAMES       : ordered list of the 12 EHR column names
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from typing import Dict

# ── Constants ──────────────────────────────────────────────────────────────────

EHR_FEATURE_NAMES = [
    "Age", "PackYears", "SUVmax",
    "NoduleDiam_mm", "SpiculationIdx", "PleuraTether",
    "FEV1_pct", "BMI", "CRP_mgL",
    "FamilyHx", "SmokingStatus", "Gender",
]

IMG_SIZE = 128

# ── Attribution helpers ────────────────────────────────────────────────────────

def normalize_attr(attr: torch.Tensor) -> np.ndarray:
    """Normalize attribution map to [0,1] using absolute magnitude."""
    a = attr.squeeze().detach().cpu().numpy()
    a = np.abs(a)
    return (a - a.min()) / (a.max() - a.min() + 1e-8)


def plot_img_attr(image, attribution, title: str = "", cmap: str = "hot", alpha: float = 0.6):
    """Three-panel figure: Input | Attribution | Overlay.

    Both attribution panels include a colorbar mapping colour → importance value,
    so the scale is explicit (0 = no attribution, 1 = maximum attribution).

    Parameters
    ----------
    image       : torch.Tensor  (C,H,W) or (1,C,H,W)
    attribution : torch.Tensor  same shape as image
    title       : suptitle string
    cmap        : matplotlib colormap for attribution (default 'hot')
    alpha       : opacity of overlay (default 0.6)

    Returns
    -------
    matplotlib Figure
    """
    img  = image.squeeze().detach().cpu().numpy()
    attr = normalize_attr(attribution)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Input"); axes[0].axis("off")

    im1 = axes[1].imshow(attr, cmap=cmap, vmin=0, vmax=1)
    axes[1].set_title("Attribution"); axes[1].axis("off")
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb1.set_label("Importance (0=none, 1=max)", fontsize=8)
    cb1.set_ticks([0, 0.25, 0.5, 0.75, 1.0])

    axes[2].imshow(img, cmap="gray")
    im2 = axes[2].imshow(attr, cmap=cmap, alpha=alpha, vmin=0, vmax=1)
    axes[2].set_title("Overlay"); axes[2].axis("off")
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    cb2.set_label("Importance", fontsize=8)
    cb2.set_ticks([0, 0.5, 1.0])

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    return fig


def plot_tabular_attr(attr_tab, feature_names=None):
    """Horizontal bar chart for tabular feature attributions.

    Red bars = positive contribution (towards predicted class).
    Blue bars = negative contribution (against predicted class).
    """
    values = attr_tab.squeeze().detach().cpu().numpy()
    n = len(values)
    names  = feature_names or [f"feat_{i}" for i in range(n)]
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in values]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.barh(names, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Attribution score  (red=positive / blue=negative contribution)")
    ax.set_title("Tabular Feature Importance")
    plt.tight_layout()
    return fig


def plot_modality_importance(imp_dict: Dict[str, float], title: str = "Modality Attribution Share"):
    """Pie chart showing relative attribution share per modality."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(
        list(imp_dict.values()),
        labels=list(imp_dict.keys()),
        autopct="%1.1f%%",
        startangle=90,
        colors=["#2ecc71", "#e74c3c", "#3498db"],
    )
    ax.set_title(title)
    plt.tight_layout()
    return fig


def overlay_attribution(image, attribution, alpha: float = 0.5, cmap: str = "hot", title: str = ""):
    """Single-panel heatmap overlay with colorbar."""
    attr_np = normalize_attr(attribution)
    img_np  = image.squeeze().detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img_np, cmap="gray")
    im = ax.imshow(attr_np, cmap=cmap, alpha=alpha, vmin=0, vmax=1)
    ax.axis("off"); ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Importance", fontsize=8)
    cb.set_ticks([0, 0.5, 1.0])
    return fig


def plot_dual_attr(img1, attr1, img2, attr2,
                   title1: str = "Modality 1", title2: str = "Modality 2",
                   cmap: str = "hot", alpha: float = 0.5, suptitle: str = ""):
    """Two-modality 2×3 panel: (input | attribution | overlay) × 2 rows.

    Each attribution cell has a colorbar indicating importance magnitude.
    """
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for row, (img, attr, ttl) in enumerate([(img1, attr1, title1), (img2, attr2, title2)]):
        img_np  = img.squeeze().detach().cpu().numpy()
        attr_np = normalize_attr(attr)

        axes[row, 0].imshow(img_np, cmap="gray")
        axes[row, 0].set_title(f"{ttl} — Input"); axes[row, 0].axis("off")

        im1 = axes[row, 1].imshow(attr_np, cmap=cmap, vmin=0, vmax=1)
        axes[row, 1].set_title(f"{ttl} — Attribution"); axes[row, 1].axis("off")
        cb1 = fig.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.04)
        cb1.set_label("Importance", fontsize=8); cb1.set_ticks([0, 0.5, 1.0])

        axes[row, 2].imshow(img_np, cmap="gray")
        im2 = axes[row, 2].imshow(attr_np, cmap=cmap, alpha=alpha, vmin=0, vmax=1)
        axes[row, 2].set_title(f"{ttl} — Overlay"); axes[row, 2].axis("off")
        cb2 = fig.colorbar(im2, ax=axes[row, 2], fraction=0.046, pad=0.04)
        cb2.set_label("Importance", fontsize=8); cb2.set_ticks([0, 0.5, 1.0])

    fig.suptitle(suptitle, fontsize=13)
    plt.tight_layout()
    return fig


# ── Model wrappers ─────────────────────────────────────────────────────────────

class MultiInputWrapper(nn.Module):
    """Routes positional args to a model that expects named (input1, input2) args.

    Required because Captum calls the model as model(input1, input2).
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.model.eval()

    def forward(self, input1, input2):
        return self.model(input1, input2)


class SegReductionWrapper(nn.Module):
    """Reduces segmentation output (B, 1, H, W) → (B, 1) via spatial mean.

    Needed because Captum requires a scalar (or class-indexed) output.
    Wraps sigmoid internally so the attribution is w.r.t. predicted probability.
    """
    def __init__(self, model: nn.Module, reduction: str = "mean"):
        super().__init__()
        self.model = model
        self.reduction = reduction

    def forward(self, input1, input2):
        out = torch.sigmoid(self.model(input1, input2))   # (B, 1, H, W)
        if self.reduction == "mean":
            return out.mean(dim=(2, 3))                   # (B, 1)
        return out.sum(dim=(2, 3))
