# %% [markdown]
# # Workshop: Multi-Modal Explainability (XAI) for Medical Imaging with Captum
# 
# **Author:** Rachid ZEGHLACHE · AI Researcher  
# > ⚠️ **All data in this notebook is synthetic. No patient data is used.**
# 
# ---
# 
# ### Abstract
# Medical AI models increasingly fuse multiple imaging modalities — CT scans, MRI sequences, and clinical records — to make high-stakes decisions. This workshop teaches you to *explain* such multi-modal models using [Captum](https://captum.ai/), PyTorch's interpretability library. You will build three complete XAI pipelines covering **Classification (Image + Tabular)**, **Regression (Image + Image)**, and **Segmentation (Image + Image → Mask)**, all on procedurally generated data with known ground-truth signal locations so explanations can be visually verified.
# 
# ---
# 
# ### Table of Contents
# 1. [Environment Setup & Imports](#sec1)
# 2. [XAI Taxonomy Diagram](#sec2)
# 3. [Utility Functions & Model Wrappers](#sec3)
# 4. [Dummy Data Generators](#sec4)
# 5. [Dataset & DataLoader Builders](#sec5)
# 6. [Sample Visualization](#sec6)
# 7. [TASK A — Multi-Modal Classification (Image + Tabular)](#secA)
# 8. [TASK B — Multi-Modal Regression (Image + Image)](#secB)
# 9. [TASK C — Multi-Modal Segmentation (Image + Image)](#secC)
# 10. [Clinical Validation Framework](#sec7)

# %% [markdown]
# ---
# <a id="sec1"></a>
# ## Section 1 — Environment Setup & Imports

# %%
# [RUN ONCE] Install dependencies
# Force-reinstall numpy first to avoid ABI binary incompatibility errors,
# then install the remaining packages against the fresh numpy build.
import subprocess, sys

def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", *args])

pip("install", "--upgrade", "numpy", "--quiet")
pip("install", "--upgrade", "captum", "torchvision", "seaborn", "scikit-learn", "--quiet")

print("All dependencies installed. Please restart the kernel/runtime, then re-run from cell 2 onward.")


# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from captum.attr import (
    IntegratedGradients,
    DeepLift,
    GradientShap,
    Saliency,
    Occlusion,
    FeatureAblation,
    LayerGradCam,
    LayerAttribution,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"Using device: {DEVICE}")

# %% [markdown]
# ---
# <a id="sec2"></a>
# ## Section 2 — XAI Taxonomy
# 
# ### Why XAI in Medicine?
# - **Clinical trust:** Clinicians need to understand *why* a model made a decision before acting on it.
# - **Regulatory requirements:** EU AI Act and FDA guidance mandate explainability for high-risk AI systems.
# - **Black-box problem:** Deep networks compress information in ways that are not directly interpretable.
# - **Global vs Local:** *Global* explanations describe overall model behavior; *Local* explanations explain a single prediction.
# 
# ### Multi-Modal Challenge
# Single-input XAI tells you *where* a model looked in one image. Multi-modal XAI must also answer:
# > "How much did each modality (CT vs. EHR, T1 vs. T2, FLAIR vs. T1ce) contribute?"
# 
# **Captum's tuple-input API** elegantly solves this:
# ```python
# attr1, attr2 = method.attribute(
#     inputs=(x1, x2),
#     baselines=(b1, b2),
#     target=class_idx,
# )
# ```

# %%
# XAI Taxonomy diagram
fig, ax = plt.subplots(figsize=(12, 5))
ax.axis("off")

taxonomy = {
    "Gradient-based": ["Saliency", "Integrated Gradients", "DeepLIFT", "GradCAM", "GradientSHAP"],
    "Perturbation-based": ["Occlusion", "LIME", "SHAP", "Feature Ablation"],
    "Attention-based": ["Attention Rollout", "DINO", "Cross-Attention (Transformers)"],
}
colors = {"Gradient-based": "#3498db", "Perturbation-based": "#e74c3c", "Attention-based": "#2ecc71"}
x_positions = [0.18, 0.50, 0.82]

ax.text(0.5, 0.92, "XAI Methods", ha="center", va="center", fontsize=16,
        fontweight="bold", transform=ax.transAxes)

for i, (family, methods) in enumerate(taxonomy.items()):
    x = x_positions[i]
    color = colors[family]
    ax.text(x, 0.75, family, ha="center", va="center", fontsize=12,
            fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=color, edgecolor="none"),
            transform=ax.transAxes)
    for j, m in enumerate(methods):
        y = 0.55 - j * 0.12
        ax.text(x, y, m, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=color, alpha=0.25, edgecolor=color),
                transform=ax.transAxes)

# Captum cheat-sheet
cheat = (
    "Captum Cheat-Sheet\n"
    "──────────────────────────────────────────────\n"
    "ig  = IntegratedGradients(model)\n"
    "a1, a2 = ig.attribute(\n"
    "    inputs=(x1, x2),\n"
    "    baselines=(b1, b2),\n"
    "    target=class_idx,   # None for regression\n"
    "    n_steps=50,\n"
    ")"
)
ax.text(0.5, -0.08, cheat, ha="center", va="top", fontsize=8,
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="#f0f0f0", edgecolor="#999"),
        transform=ax.transAxes)

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# <a id="sec3"></a>
# ## Section 3 — Utility Functions & Model Wrappers

# %%
# ── Utilities ──────────────────────────────────────────────────────────────────

def normalize_attr(attr: torch.Tensor) -> np.ndarray:
    """Normalize attribution map to [0,1] (absolute magnitude)."""
    a = attr.squeeze().detach().cpu().numpy()
    a = np.abs(a)
    return (a - a.min()) / (a.max() - a.min() + 1e-8)


def plot_img_attr(image, attribution, title="", cmap="hot", alpha=0.6):
    """Show input image, attribution heatmap, and overlay side by side."""
    img = image.squeeze().detach().cpu().numpy()
    attr = normalize_attr(attribution)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img, cmap="gray");           axes[0].set_title("Input")
    axes[1].imshow(attr, cmap=cmap);            axes[1].set_title("Attribution")
    axes[2].imshow(img, cmap="gray")
    axes[2].imshow(attr, cmap=cmap, alpha=alpha); axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    return fig


def plot_tabular_attr(attr_tab, feature_names=None):
    """Horizontal bar chart of tabular feature attributions."""
    values = attr_tab.squeeze().detach().cpu().numpy()
    n = len(values)
    names = feature_names or [f"feat_{i}" for i in range(n)]
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in values]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.barh(names, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Attribution score")
    ax.set_title("Tabular Feature Importance")
    plt.tight_layout()
    return fig


def plot_modality_importance(imp_dict: dict, title="Modality Attribution Share"):
    """Pie chart of per-modality attribution importance."""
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


def overlay_attribution(image, attribution, alpha=0.5, cmap="hot", title=""):
    """Overlay normalized attribution heatmap on grayscale image."""
    attr_np = normalize_attr(attribution)
    img_np  = image.squeeze().detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img_np, cmap="gray")
    ax.imshow(attr_np, cmap=cmap, alpha=alpha)
    ax.axis("off")
    ax.set_title(title)
    return fig


print("Utility functions defined.")

# %%
# ── Model Wrappers ─────────────────────────────────────────────────────────────

class MultiInputWrapper(nn.Module):
    """Routes positional args to a model that expects named (input1, input2) args.
    Required because Captum calls the model as model(input1, input2)."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.model.eval()

    def forward(self, input1, input2):
        return self.model(input1, input2)


class SegReductionWrapper(nn.Module):
    """Reduces segmentation output (B, 1, H, W) → (B, 1) via spatial mean.
    Needed because Captum requires a scalar (or class-indexed) output."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input1, input2):
        out = self.model(input1, input2)   # (B, 1, H, W)
        return out.mean(dim=(2, 3))        # (B, 1)


print("Model wrappers defined.")

# %% [markdown]
# ---
# <a id="sec4"></a>
# ## Section 4 — Dummy Data Generators
# 
# All data is **procedurally generated** with planted ground-truth signals in specific spatial regions. This lets us visually verify that XAI maps highlight the right areas.
# 
# | Task | Modalities | Planted Signal |
# |------|-----------|----------------|
# | Classification | CT (64×64) + 8 tabular features | Blob left (label=0) or right (label=1); features 0–2 discriminative |
# | Regression | T1 MRI + T2 MRI | T1 top-left quadrant scales with score; T2 bottom-right |
# | Segmentation | FLAIR + T1ce | Elliptical lesion at random position; bright in FLAIR, dim in T1ce |

# %%
def generate_cls_sample(label, img_size=64, n_tabular=8, seed=None):
    """CT-like image + EHR tabular for binary classification.
    
    Signal:
      - Image: Gaussian blob in left half (label=0) or right half (label=1)
      - Tabular features 0–2 carry discriminative signal; 3–7 are noise
    """
    rng = np.random.default_rng(seed)
    img = rng.normal(0.2, 0.05, (img_size, img_size)).astype(np.float32)
    center_x = img_size // 4 if label == 0 else 3 * img_size // 4
    y, x = np.ogrid[:img_size, :img_size]
    mask = (x - center_x) ** 2 + (y - img_size // 2) ** 2 < (img_size // 8) ** 2
    img[mask] += 0.6
    img = np.clip(img, 0, 1)
    tab = rng.normal(0, 1, n_tabular).astype(np.float32)
    tab[0] = float(label) * 2.0 + rng.normal(0, 0.3)
    tab[1] = float(label) * 1.5 + rng.normal(0, 0.3)
    tab[2] = float(1 - label) * 1.5 + rng.normal(0, 0.3)
    return (
        torch.tensor(img).unsqueeze(0).unsqueeze(0),   # (1, 1, H, W)
        torch.tensor(tab).unsqueeze(0),                 # (1, 8)
        torch.tensor([label]),                          # (1,)
    )


def generate_reg_sample(score, img_size=64, seed=None):
    """T1 + T2 MRI pair for continuous biomarker regression.
    
    Signal:
      - T1 top-left quadrant intensity scales with score
      - T2 bottom-right quadrant intensity scales with score
    """
    rng = np.random.default_rng(seed)
    t1 = rng.normal(0.3, 0.05, (img_size, img_size)).astype(np.float32)
    t2 = rng.normal(0.3, 0.05, (img_size, img_size)).astype(np.float32)
    h2 = img_size // 2
    t1[:h2, :h2] += float(score) * 0.5
    t2[h2:, h2:] += float(score) * 0.5
    t1, t2 = np.clip(t1, 0, 1), np.clip(t2, 0, 1)
    return (
        torch.tensor(t1).unsqueeze(0).unsqueeze(0),    # (1, 1, H, W)
        torch.tensor(t2).unsqueeze(0).unsqueeze(0),    # (1, 1, H, W)
        torch.tensor([[score]], dtype=torch.float32),  # (1, 1)
    )


def generate_seg_sample(img_size=64, seed=None):
    """FLAIR + T1ce MRI pair with elliptical lesion mask for segmentation.
    
    Signal:
      - Bright elliptical lesion at random position in FLAIR (+0.5)
      - Same lesion at lower contrast in T1ce (+0.2)
    """
    rng = np.random.default_rng(seed)
    flair = rng.normal(0.2, 0.05, (img_size, img_size)).astype(np.float32)
    t1ce  = rng.normal(0.2, 0.05, (img_size, img_size)).astype(np.float32)
    mask  = np.zeros((img_size, img_size), dtype=np.float32)
    cx, cy = rng.integers(20, img_size - 20, size=2)
    rx, ry = rng.integers(5, 12, size=2)
    y, x = np.ogrid[:img_size, :img_size]
    lesion = ((x - cx) ** 2 / rx ** 2 + (y - cy) ** 2 / ry ** 2) <= 1
    flair[lesion] += 0.5
    t1ce[lesion]  += 0.2
    mask[lesion]   = 1.0
    flair, t1ce = np.clip(flair, 0, 1), np.clip(t1ce, 0, 1)
    return (
        torch.tensor(flair).unsqueeze(0).unsqueeze(0),  # (1, 1, H, W)
        torch.tensor(t1ce).unsqueeze(0).unsqueeze(0),   # (1, 1, H, W)
        torch.tensor(mask).unsqueeze(0).unsqueeze(0),   # (1, 1, H, W)
    )


print("Data generators defined.")

# %% [markdown]
# ---
# <a id="sec5"></a>
# ## Section 5 — Dataset & DataLoader Builders

# %%
from torch.utils.data import Dataset, DataLoader

N_SAMPLES = 200
IMG_SIZE  = 64


class ClsDataset(Dataset):
    def __init__(self, n=N_SAMPLES, img_size=IMG_SIZE, seed=0):
        self.samples = [
            generate_cls_sample(i % 2, img_size=img_size, seed=seed + i)
            for i in range(n)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, tab, label = self.samples[idx]
        return img.squeeze(0), tab.squeeze(0), label.squeeze(0)


class RegDataset(Dataset):
    def __init__(self, n=N_SAMPLES, img_size=IMG_SIZE, seed=0):
        rng = np.random.default_rng(seed)
        scores = rng.uniform(0, 1, n).tolist()
        self.samples = [
            generate_reg_sample(s, img_size=img_size, seed=seed + i)
            for i, s in enumerate(scores)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        t1, t2, score = self.samples[idx]
        return t1.squeeze(0), t2.squeeze(0), score.squeeze(0)


class SegDataset(Dataset):
    def __init__(self, n=N_SAMPLES, img_size=IMG_SIZE, seed=0):
        self.samples = [
            generate_seg_sample(img_size=img_size, seed=seed + i)
            for i in range(n)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        flair, t1ce, mask = self.samples[idx]
        return flair.squeeze(0), t1ce.squeeze(0), mask.squeeze(0)


cls_loader  = DataLoader(ClsDataset(),  batch_size=16, shuffle=True)
reg_loader  = DataLoader(RegDataset(),  batch_size=16, shuffle=True)
seg_loader  = DataLoader(SegDataset(),  batch_size=8,  shuffle=True)

# XAI dataloaders (batch_size=1 for instance-level attribution)
cls_xai_loader = DataLoader(ClsDataset(n=20), batch_size=1, shuffle=False)
reg_xai_loader = DataLoader(RegDataset(n=20), batch_size=1, shuffle=False)
seg_xai_loader = DataLoader(SegDataset(n=20), batch_size=1, shuffle=False)

print("Datasets built:", len(cls_loader.dataset), "cls |",
      len(reg_loader.dataset), "reg |", len(seg_loader.dataset), "seg samples")

# %% [markdown]
# ---
# <a id="sec6"></a>
# ## Section 6 — Sample Visualization
# 
# Let's inspect one sample per task to confirm the planted signals are visible.

# %%
fig, axes = plt.subplots(3, 4, figsize=(16, 12))

# ── Classification sample ────────────────────────────────────────────────────
for col, label in enumerate([0, 1]):
    img, tab, lbl = generate_cls_sample(label, seed=col)
    axes[0, col].imshow(img.squeeze(), cmap="gray")
    axes[0, col].set_title(f"CT — label={'Healthy' if label==0 else 'Pathological'}")
    axes[0, col].axis("off")
    # Tabular bar chart
    vals = tab.squeeze().numpy()
    colors = ["#e74c3c" if i < 3 else "#aaaaaa" for i in range(len(vals))]
    axes[0, col + 2].barh([f"f{i}" for i in range(len(vals))], vals, color=colors)
    axes[0, col + 2].axvline(0, color="black", lw=0.8)
    axes[0, col + 2].set_title(f"EHR features (label={label})")
    axes[0, col + 2].set_xlabel("Value")

# ── Regression sample ────────────────────────────────────────────────────────
t1, t2, score = generate_reg_sample(0.8, seed=10)
axes[1, 0].imshow(t1.squeeze(), cmap="gray")
axes[1, 0].set_title("T1 MRI (score=0.8)\n↑ Signal: top-left quadrant")
axes[1, 0].axis("off")
axes[1, 1].imshow(t2.squeeze(), cmap="gray")
axes[1, 1].set_title("T2 MRI (score=0.8)\n↑ Signal: bottom-right quadrant")
axes[1, 1].axis("off")
# Highlight quadrants
import matplotlib.patches as patches
for ax, quad in zip([axes[1, 0], axes[1, 1]], [(0, 0), (32, 32)]):
    rect = patches.Rectangle(quad, 32, 32, linewidth=2, edgecolor='red', facecolor='none')
    ax.add_patch(rect)

axes[1, 2].text(0.5, 0.5, f"Regression target\nscore = 0.80", ha='center', va='center',
                fontsize=14, transform=axes[1, 2].transAxes)
axes[1, 2].axis("off")
axes[1, 3].axis("off")

# ── Segmentation sample ──────────────────────────────────────────────────────
flair, t1ce, mask = generate_seg_sample(seed=20)
axes[2, 0].imshow(flair.squeeze(), cmap="gray")
axes[2, 0].set_title("FLAIR (lesion: bright)")
axes[2, 0].axis("off")
axes[2, 1].imshow(t1ce.squeeze(), cmap="gray")
axes[2, 1].set_title("T1ce (lesion: dim)")
axes[2, 1].axis("off")
axes[2, 2].imshow(mask.squeeze(), cmap="Reds")
axes[2, 2].set_title("Ground-truth mask")
axes[2, 2].axis("off")
axes[2, 3].imshow(flair.squeeze(), cmap="gray")
axes[2, 3].imshow(mask.squeeze(), cmap="Reds", alpha=0.5)
axes[2, 3].set_title("FLAIR + mask overlay")
axes[2, 3].axis("off")

plt.suptitle("Task Samples — Planted Ground-Truth Signals", fontsize=15, y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# <a id="secA"></a>
# ## TASK A — Multi-Modal Classification (Image + Tabular)
# 
# **Clinical analogy:** Fusing a CT scan with structured EHR data to predict pathology presence.
# 
# **Architecture**
# ```
# Image Stream: Conv(1→16)→ReLU→MaxPool → Conv(16→32)→ReLU→MaxPool → AdaptiveAvgPool → Linear(512→64)→ReLU
# Tabular Stream: Linear(8→32)→ReLU → Linear(32→32)→ReLU
# Fusion: cat[64+32] → Linear(96→64)→ReLU → Linear(64→2)
# ```

# %%
class FusionClassifier(nn.Module):
    def __init__(self, n_tabular=8):
        super().__init__()
        # Image stream — store as sequential for LayerGradCAM access
        self.image_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 64→32
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 32→16
        )
        self.img_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
        )
        # Tabular stream
        self.tab_encoder = nn.Sequential(
            nn.Linear(n_tabular, 32), nn.ReLU(),
            nn.Linear(32, 32),        nn.ReLU(),
        )
        # Fusion head
        self.fusion = nn.Sequential(
            nn.Linear(64 + 32, 64), nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, image, tabular):
        img_feat = self.img_head(self.image_encoder(image))
        tab_feat = self.tab_encoder(tabular)
        return self.fusion(torch.cat([img_feat, tab_feat], dim=1))


cls_model = FusionClassifier(n_tabular=8).to(DEVICE)
print("FusionClassifier:", sum(p.numel() for p in cls_model.parameters()), "parameters")

# %%
# [PRE-RUN] Training loop — Classification
optimizer = torch.optim.Adam(cls_model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

cls_model.train()
for epoch in range(30):
    total_loss, correct, total = 0.0, 0, 0
    for img, tab, label in cls_loader:
        img, tab, label = img.to(DEVICE), tab.to(DEVICE), label.to(DEVICE)
        optimizer.zero_grad()
        logits = cls_model(img, tab)
        loss = criterion(logits, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(label)
        correct += (logits.argmax(1) == label).sum().item()
        total += len(label)
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d} | loss={total_loss/total:.4f} | acc={correct/total:.1%}")

torch.save(cls_model.state_dict(), "cls_model.pt")
print("Saved cls_model.pt")

# %%
# [LIVE] Integrated Gradients — Classification (Image + Tabular)
cls_model.eval()

# Grab one sample
img_xai, tab_xai, label_xai = next(iter(cls_xai_loader))
img_xai = img_xai.to(DEVICE).requires_grad_(True)
tab_xai = tab_xai.to(DEVICE).requires_grad_(True)

with torch.no_grad():
    pred_class = cls_model(img_xai, tab_xai).argmax(1).item()

ig = IntegratedGradients(cls_model)
attr_img_ig, attr_tab_ig = ig.attribute(
    inputs=(img_xai, tab_xai),
    baselines=(torch.zeros_like(img_xai), torch.zeros_like(tab_xai)),
    target=pred_class,
    n_steps=50,
    return_convergence_delta=False,
)

print(f"Predicted class: {'Pathological' if pred_class==1 else 'Healthy'}")
print(f"True label:      {'Pathological' if label_xai.item()==1 else 'Healthy'}")

# Spatial heatmap
plot_img_attr(img_xai, attr_img_ig, title=f"IG · Image Attribution (class={pred_class})")
plt.show()

# Tabular bar chart — features 0–2 should dominate
FEAT_NAMES = [f"feat_{i}" + (" ★" if i < 3 else "") for i in range(8)]
plot_tabular_attr(attr_tab_ig, feature_names=FEAT_NAMES)
plt.show()

# %%
# [LIVE] DeepLIFT — Classification
dl = DeepLift(cls_model)
attr_img_dl, attr_tab_dl = dl.attribute(
    inputs=(img_xai, tab_xai),
    baselines=(torch.zeros_like(img_xai), torch.zeros_like(tab_xai)),
    target=pred_class,
)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(normalize_attr(attr_img_ig), cmap="hot"); axes[0].set_title("IG · Image"); axes[0].axis("off")
axes[1].imshow(normalize_attr(attr_img_dl), cmap="hot"); axes[1].set_title("DeepLIFT · Image"); axes[1].axis("off")
plt.suptitle("IG vs DeepLIFT — Spatial Attribution")
plt.tight_layout(); plt.show()

# Side-by-side tabular
fig, axes = plt.subplots(1, 2, figsize=(14, 3))
for ax, attr, name in zip(axes, [attr_tab_ig, attr_tab_dl], ["IG", "DeepLIFT"]):
    vals = attr.squeeze().detach().cpu().numpy()
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in vals]
    ax.barh(FEAT_NAMES, vals, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"{name} · Tabular Attribution")
plt.tight_layout(); plt.show()

# %%
# [LIVE] GradientSHAP — Classification
gs = GradientShap(cls_model)
# Build stochastic baseline distribution (10 random samples per modality)
baseline_img_dist = torch.randn(10, *img_xai.shape[1:]).to(DEVICE)
baseline_tab_dist = torch.randn(10, *tab_xai.shape[1:]).to(DEVICE)

attr_img_gs, attr_tab_gs = gs.attribute(
    inputs=(img_xai, tab_xai),
    baselines=(baseline_img_dist, baseline_tab_dist),
    target=pred_class,
    n_samples=10,
    stdevs=0.1,
)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, attr, name in zip(axes, [attr_img_ig, attr_img_dl, attr_img_gs], ["IG", "DeepLIFT", "GradSHAP"]):
    ax.imshow(normalize_attr(attr), cmap="hot")
    ax.set_title(name); ax.axis("off")
plt.suptitle("Image Attribution Comparison (Classification)")
plt.tight_layout(); plt.show()

# %%
# [LIVE] LayerGradCAM — Image Stream Only
# GradCAM targets the last conv layer of the image encoder

# Wrapper that passes only image (tabular is fixed via closure)
class ImageOnlyWrapper(nn.Module):
    def __init__(self, model, tab):
        super().__init__()
        self.model = model
        self.tab = tab
    def forward(self, image):
        return self.model(image, self.tab)

img_only_model = ImageOnlyWrapper(cls_model, tab_xai).to(DEVICE)
target_layer = cls_model.image_encoder[-1]  # last Conv2d block

gcam = LayerGradCam(img_only_model, target_layer)
cam = gcam.attribute(img_xai, target=pred_class)
cam_upsampled = LayerAttribution.interpolate(cam, img_xai.shape[2:])

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, attr, name in zip(axes, [attr_img_ig, attr_img_dl, attr_img_gs, cam_upsampled],
                           ["IG", "DeepLIFT", "GradSHAP", "GradCAM"]):
    ax.imshow(img_xai.squeeze().detach().cpu().numpy(), cmap="gray")
    ax.imshow(normalize_attr(attr), cmap="hot", alpha=0.5)
    ax.set_title(name); ax.axis("off")
plt.suptitle("2×2 Attribution Comparison — Classification (Overlay)")
plt.tight_layout(); plt.show()

print("Note: GradCAM only attributes the image stream. Pair with tabular IG for full picture.")

# %%
# [LIVE] Occlusion Sensitivity — Classification
cls_wrapper = MultiInputWrapper(cls_model)

occ = Occlusion(cls_wrapper)
attr_img_occ, attr_tab_occ = occ.attribute(
    inputs=(img_xai, tab_xai),
    sliding_window_shapes=((1, 8, 8), (1,)),
    target=pred_class,
    strides=((1, 4, 4), (1,)),
    baselines=(0.0, 0.0),
)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(img_xai.squeeze().detach().cpu().numpy(), cmap="gray")
axes[0].imshow(normalize_attr(attr_img_occ), cmap="hot", alpha=0.5)
axes[0].set_title("Occlusion · Image"); axes[0].axis("off")

vals_occ = attr_tab_occ.squeeze().detach().cpu().numpy()
colors = ["#e74c3c" if v > 0 else "#3498db" for v in vals_occ]
axes[1].barh(FEAT_NAMES, vals_occ, color=colors)
axes[1].axvline(0, color="black", lw=0.8)
axes[1].set_title("Occlusion · Tabular")
plt.suptitle("Occlusion Sensitivity (Perturbation Baseline)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ---
# <a id="secB"></a>
# ## TASK B — Multi-Modal Regression (Image + Image)
# 
# **Clinical analogy:** Combining T1 and T2 MRI sequences to predict a continuous biomarker (e.g., tumor volume, EDSS score).
# 
# - T1 top-left quadrant signal scales with score → IG should highlight top-left in T1
# - T2 bottom-right quadrant signal scales with score → IG should highlight bottom-right in T2
# 
# For regression, Captum uses `target=0` to select the single scalar output neuron.

# %%
class FusionRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        def _stream():
            return nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                nn.Linear(32, 64), nn.ReLU(),
            )

        self.t1_stream = _stream()
        self.t2_stream = _stream()
        self.fusion = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, t1, t2):
        return self.fusion(torch.cat([self.t1_stream(t1), self.t2_stream(t2)], dim=1))


reg_model = FusionRegressor().to(DEVICE)
print("FusionRegressor:", sum(p.numel() for p in reg_model.parameters()), "parameters")

# %%
# [PRE-RUN] Training loop — Regression
reg_optimizer = torch.optim.Adam(reg_model.parameters(), lr=1e-3)
reg_criterion = nn.MSELoss()

reg_model.train()
for epoch in range(50):
    total_loss, total = 0.0, 0
    for t1, t2, score in reg_loader:
        t1, t2, score = t1.to(DEVICE), t2.to(DEVICE), score.to(DEVICE)
        reg_optimizer.zero_grad()
        pred = reg_model(t1, t2)
        loss = reg_criterion(pred, score)
        loss.backward()
        reg_optimizer.step()
        total_loss += loss.item() * len(score)
        total += len(score)
    if (epoch + 1) % 10 == 0:
        rmse = (total_loss / total) ** 0.5
        print(f"Epoch {epoch+1:3d} | RMSE={rmse:.4f}")

torch.save(reg_model.state_dict(), "reg_model.pt")
print("Saved reg_model.pt")

# %%
# [LIVE] IG + Modality Importance — Regression
reg_model.eval()

t1_xai, t2_xai, score_xai = next(iter(reg_xai_loader))
t1_xai = t1_xai.to(DEVICE).requires_grad_(True)
t2_xai = t2_xai.to(DEVICE).requires_grad_(True)

ig_reg = IntegratedGradients(reg_model)
attr_t1, attr_t2 = ig_reg.attribute(
    inputs=(t1_xai, t2_xai),
    baselines=(torch.zeros_like(t1_xai), torch.zeros_like(t2_xai)),
    target=0,   # single scalar output → neuron index 0
    n_steps=50,
)

# Verify spatial regions
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes[0, 0].imshow(t1_xai.squeeze().detach().cpu().numpy(), cmap="gray")
axes[0, 0].set_title("T1 input"); axes[0, 0].axis("off")
axes[0, 1].imshow(normalize_attr(attr_t1), cmap="hot")
axes[0, 1].set_title("IG · T1 (expected: top-left)"); axes[0, 1].axis("off")
axes[0, 2].imshow(t1_xai.squeeze().detach().cpu().numpy(), cmap="gray")
axes[0, 2].imshow(normalize_attr(attr_t1), cmap="hot", alpha=0.5)
axes[0, 2].set_title("T1 overlay"); axes[0, 2].axis("off")

axes[1, 0].imshow(t2_xai.squeeze().detach().cpu().numpy(), cmap="gray")
axes[1, 0].set_title("T2 input"); axes[1, 0].axis("off")
axes[1, 1].imshow(normalize_attr(attr_t2), cmap="hot")
axes[1, 1].set_title("IG · T2 (expected: bottom-right)"); axes[1, 1].axis("off")
axes[1, 2].imshow(t2_xai.squeeze().detach().cpu().numpy(), cmap="gray")
axes[1, 2].imshow(normalize_attr(attr_t2), cmap="hot", alpha=0.5)
axes[1, 2].set_title("T2 overlay"); axes[1, 2].axis("off")

plt.suptitle(f"IG Regression (score={score_xai.item():.3f})")
plt.tight_layout(); plt.show()

# Modality importance
imp_t1 = attr_t1.abs().mean().item()
imp_t2 = attr_t2.abs().mean().item()
total_imp = imp_t1 + imp_t2
print(f"T1 contribution: {imp_t1/total_imp:.1%}  |  T2 contribution: {imp_t2/total_imp:.1%}")
plot_modality_importance({"T1 MRI": imp_t1, "T2 MRI": imp_t2})
plt.show()

# %%
# [LIVE] DeepLIFT & Saliency comparison — Regression
dl_reg  = DeepLift(reg_model)
sal_reg = Saliency(reg_model)

attr_t1_dl, attr_t2_dl = dl_reg.attribute(
    inputs=(t1_xai, t2_xai),
    baselines=(torch.zeros_like(t1_xai), torch.zeros_like(t2_xai)),
    target=0,
)
attr_t1_sal, attr_t2_sal = sal_reg.attribute(
    inputs=(t1_xai, t2_xai),
    target=0,
    abs=False,
)

methods = ["IG", "DeepLIFT", "Saliency"]
attrs_t1 = [attr_t1, attr_t1_dl, attr_t1_sal]
attrs_t2 = [attr_t2, attr_t2_dl, attr_t2_sal]

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for col, (name, a1, a2) in enumerate(zip(methods, attrs_t1, attrs_t2)):
    axes[0, col].imshow(normalize_attr(a1), cmap="hot")
    axes[0, col].set_title(f"{name} · T1"); axes[0, col].axis("off")
    axes[1, col].imshow(normalize_attr(a2), cmap="hot")
    axes[1, col].set_title(f"{name} · T2"); axes[1, col].axis("off")
plt.suptitle("IG / DeepLIFT / Saliency — T1 (top) vs T2 (bottom)")
plt.tight_layout(); plt.show()

# %%
# [LIVE] Feature Ablation — Modality-Level Importance
reg_wrapper = MultiInputWrapper(reg_model)
fa = FeatureAblation(reg_wrapper)

# Assign all T1 pixels to group 1, all T2 pixels to group 2
mask_t1 = torch.ones_like(t1_xai, dtype=torch.long)          # group 1
mask_t2 = torch.ones_like(t2_xai, dtype=torch.long) * 2      # group 2

fa_attr_t1, fa_attr_t2 = fa.attribute(
    inputs=(t1_xai, t2_xai),
    feature_mask=(mask_t1, mask_t2),
    baselines=(torch.zeros_like(t1_xai), torch.zeros_like(t2_xai)),
    target=0,
)

with torch.no_grad():
    full_pred  = reg_model(t1_xai, t2_xai).item()
    zero_t1    = reg_model(torch.zeros_like(t1_xai), t2_xai).item()
    zero_t2    = reg_model(t1_xai, torch.zeros_like(t2_xai)).item()

print(f"Full prediction:    {full_pred:.4f}")
print(f"Ablate T1 → zero:  {zero_t1:.4f}  (drop: {full_pred - zero_t1:+.4f})")
print(f"Ablate T2 → zero:  {zero_t2:.4f}  (drop: {full_pred - zero_t2:+.4f})")

# Modality importance via ablation
drop_t1 = abs(full_pred - zero_t1)
drop_t2 = abs(full_pred - zero_t2)
plot_modality_importance({"T1 (ablated)": drop_t1, "T2 (ablated)": drop_t2},
                         title="Modality Importance via Feature Ablation")
plt.show()

# %% [markdown]
# ---
# <a id="secC"></a>
# ## TASK C — Multi-Modal Segmentation (Image + Image → Pixel Mask)
# 
# **Clinical analogy:** Using FLAIR + T1ce sequences to segment brain tumor lesions (BraTS-inspired).
# 
# **Key XAI challenge for segmentation:** Captum needs a scalar output. We use `SegReductionWrapper` to collapse `(B, 1, H, W)` → `(B, 1)` via spatial mean, enabling gradient flow through a single target neuron.
# 
# **Expected result:** IG attribution for FLAIR should concentrate on the bright elliptical lesion region; T1ce attribution should show the same lesion at lower intensity.

# %%
class FusionUNet(nn.Module):
    """Lightweight dual-encoder U-Net for two-modality segmentation."""

    def __init__(self):
        super().__init__()
        # FLAIR encoder
        self.flair_enc1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU())
        self.flair_pool1 = nn.MaxPool2d(2)
        self.flair_enc2 = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
        self.flair_pool2 = nn.MaxPool2d(2)
        self.flair_last_conv = self.flair_enc2  # reference for GradCAM

        # T1ce encoder (identical structure)
        self.t1ce_enc1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU())
        self.t1ce_pool1 = nn.MaxPool2d(2)
        self.t1ce_enc2 = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
        self.t1ce_pool2 = nn.MaxPool2d(2)
        self.t1ce_last_conv = self.t1ce_enc2  # reference for GradCAM

        # Bottleneck fusion
        self.bottleneck = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())

        # Decoder
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU())  # skip from flair_enc1
        self.up2 = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())
        self.out_conv = nn.Conv2d(8, 1, 1)   # logits (no sigmoid — use BCEWithLogitsLoss)

    def forward(self, flair, t1ce):
        # FLAIR branch
        f1 = self.flair_enc1(flair)
        f2 = self.flair_enc2(self.flair_pool1(f1))
        fb = self.flair_pool2(f2)

        # T1ce branch
        t1 = self.t1ce_enc1(t1ce)
        t2 = self.t1ce_enc2(self.t1ce_pool1(t1))
        tb = self.t1ce_pool2(t2)

        # Fusion at bottleneck
        x = self.bottleneck(torch.cat([fb, tb], dim=1))

        # Decoder with skip from flair encoder level 1
        x = self.up1(x)
        x = self.dec1(torch.cat([x, f2], dim=1))
        x = self.up2(x)
        x = self.dec2(x)
        return self.out_conv(x)   # (B, 1, H, W) logits


seg_model = FusionUNet().to(DEVICE)
print("FusionUNet:", sum(p.numel() for p in seg_model.parameters()), "parameters")

# %%
# [PRE-RUN] Training loop — Segmentation
seg_optimizer = torch.optim.Adam(seg_model.parameters(), lr=1e-3)
seg_criterion = nn.BCEWithLogitsLoss()

seg_model.train()
for epoch in range(40):
    total_loss, total = 0.0, 0
    for flair_b, t1ce_b, mask_b in seg_loader:
        flair_b, t1ce_b, mask_b = flair_b.to(DEVICE), t1ce_b.to(DEVICE), mask_b.to(DEVICE)
        seg_optimizer.zero_grad()
        logits = seg_model(flair_b, t1ce_b)
        loss = seg_criterion(logits, mask_b)
        loss.backward()
        seg_optimizer.step()
        total_loss += loss.item() * len(mask_b)
        total += len(mask_b)
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d} | loss={total_loss/total:.4f}")

# Dice coefficient on training set
seg_model.eval()
dice_scores = []
with torch.no_grad():
    for flair_b, t1ce_b, mask_b in seg_loader:
        flair_b, t1ce_b, mask_b = flair_b.to(DEVICE), t1ce_b.to(DEVICE), mask_b.to(DEVICE)
        pred = torch.sigmoid(seg_model(flair_b, t1ce_b)) > 0.5
        intersection = (pred * mask_b.bool()).sum().float()
        dice = 2 * intersection / (pred.sum() + mask_b.sum() + 1e-8)
        dice_scores.append(dice.item())
print(f"Mean Dice: {np.mean(dice_scores):.4f}")

torch.save(seg_model.state_dict(), "seg_model.pt")
print("Saved seg_model.pt")

# %%
# SegXAIWrapper & lesion centroid helper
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


def get_lesion_centroid(pred_mask):
    """Return (row, col) centroid of predicted lesion, or None if empty."""
    coords = pred_mask.squeeze().nonzero(as_tuple=False).float()
    if len(coords) == 0:
        return None
    return coords.mean(0).long().tolist()


seg_xai_model = SegXAIWrapper(seg_model).to(DEVICE)
print("SegXAIWrapper and centroid helper ready.")

# %%
# [LIVE] IG — Segmentation (spatial attribution per modality)
seg_model.eval()

flair_xai, t1ce_xai, mask_xai = next(iter(seg_xai_loader))
flair_xai = flair_xai.to(DEVICE).requires_grad_(True)
t1ce_xai  = t1ce_xai.to(DEVICE).requires_grad_(True)

ig_seg = IntegratedGradients(seg_xai_model)
attr_flair, attr_t1ce = ig_seg.attribute(
    inputs=(flair_xai, t1ce_xai),
    baselines=(torch.zeros_like(flair_xai), torch.zeros_like(t1ce_xai)),
    target=0,
    n_steps=50,
)

# Predicted mask
with torch.no_grad():
    pred_mask = (torch.sigmoid(seg_model(flair_xai, t1ce_xai)) > 0.5).float()

centroid = get_lesion_centroid(pred_mask)
print(f"Predicted lesion centroid: {centroid}")
print(f"FLAIR attr max region: {normalize_attr(attr_flair).argmax()}")

# Modality importance for segmentation
imp_flair = attr_flair.abs().mean().item()
imp_t1ce  = attr_t1ce.abs().mean().item()
total_seg = imp_flair + imp_t1ce
print(f"FLAIR contribution: {imp_flair/total_seg:.1%}  |  T1ce contribution: {imp_t1ce/total_seg:.1%}")

# %%
# [LIVE] LayerGradCAM — Dual Encoder (FLAIR + T1ce branches)
#
# seg_model outputs (B, 1, H, W) — LayerGradCam needs a scalar target.
# We pass seg_xai_model (SegReductionWrapper → output=(B,1)) and target=0.

# FLAIR encoder GradCAM — pass t1ce as additional arg
gcam_flair = LayerGradCam(seg_xai_model, seg_model.flair_last_conv)
cam_flair = gcam_flair.attribute(flair_xai, additional_forward_args=(t1ce_xai,), target=0)
cam_flair_up = LayerAttribution.interpolate(cam_flair, flair_xai.shape[2:])

# T1ce encoder GradCAM — pass flair as additional arg
gcam_t1ce = LayerGradCam(seg_xai_model, seg_model.t1ce_last_conv)
cam_t1ce = gcam_t1ce.attribute(t1ce_xai, additional_forward_args=(flair_xai,), target=0)
cam_t1ce_up = LayerAttribution.interpolate(cam_t1ce, t1ce_xai.shape[2:])

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
ims = [flair_xai, t1ce_xai, cam_flair_up, cam_t1ce_up]
titles = ["FLAIR input", "T1ce input", "GradCAM · FLAIR enc", "GradCAM · T1ce enc"]
for ax, im, title in zip(axes, ims, titles):
    base = im.squeeze().detach().cpu().abs().numpy()
    ax.imshow(base, cmap="hot"); ax.set_title(title); ax.axis("off")
plt.suptitle("LayerGradCAM — Dual Encoder Attribution")
plt.tight_layout(); plt.show()

# %%
# [LIVE] Positive/Negative Attribution Decomposition

pos_attr_flair = torch.clamp(attr_flair, min=0)
neg_attr_flair = torch.clamp(attr_flair, max=0).abs()

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(flair_xai.squeeze().detach().cpu().numpy(), cmap="gray")
axes[0].set_title("FLAIR input"); axes[0].axis("off")

axes[1].imshow(normalize_attr(pos_attr_flair), cmap="Reds")
axes[1].set_title("Positive attr (FOR lesion)"); axes[1].axis("off")

axes[2].imshow(normalize_attr(neg_attr_flair), cmap="Blues")
axes[2].set_title("Negative attr (AGAINST lesion)"); axes[2].axis("off")

# Combined: RdBu diverging
combined = attr_flair.squeeze().detach().cpu().numpy()
vmax = np.abs(combined).max()
axes[3].imshow(combined, cmap="RdBu", vmin=-vmax, vmax=vmax)
axes[3].set_title("Combined (RdBu)"); axes[3].axis("off")

plt.suptitle("Positive vs Negative Attribution Decomposition — FLAIR")
plt.tight_layout(); plt.show()

# %%
# [LIVE] Cross-Modal Consistency — Dice Overlap (XAI mask vs GT mask)

attr_norm = normalize_attr(attr_flair)
# Threshold at 50% of max
xai_mask = (attr_norm > 0.5 * attr_norm.max()).astype(np.float32)
gt_mask  = mask_xai.squeeze().numpy()

intersection = (xai_mask * gt_mask).sum()
dice_xai = 2 * intersection / (xai_mask.sum() + gt_mask.sum() + 1e-8)
print(f"Dice (IG attribution mask vs GT lesion mask): {dice_xai:.4f}")
print("Interpretation: higher Dice → attribution map clinically plausible")

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(gt_mask, cmap="Reds");  axes[0].set_title("GT Lesion Mask"); axes[0].axis("off")
axes[1].imshow(xai_mask, cmap="Blues"); axes[1].set_title("IG Attribution Mask (threshold 0.5)"); axes[1].axis("off")
overlap = np.stack([gt_mask, xai_mask, np.zeros_like(gt_mask)], axis=-1)
axes[2].imshow(overlap); axes[2].set_title(f"Overlap (Dice={dice_xai:.3f})\nRed=GT  Green=XAI"); axes[2].axis("off")
plt.tight_layout(); plt.show()

# %%
# Full segmentation visualization panel
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

# Row 1 — inputs + masks
inputs_row = [
    (flair_xai.squeeze().detach().cpu().numpy(), "gray", "FLAIR"),
    (t1ce_xai.squeeze().detach().cpu().numpy(),  "gray", "T1ce"),
    (mask_xai.squeeze().numpy(),                  "Reds", "GT Mask"),
    (pred_mask.squeeze().detach().cpu().numpy(),  "Reds", "Predicted Mask"),
]
for ax, (im, cmap, title) in zip(axes[0], inputs_row):
    ax.imshow(im, cmap=cmap); ax.set_title(title); ax.axis("off")

# Row 2 — attribution maps
attr_row = [
    (flair_xai, attr_flair, "IG · FLAIR"),
    (t1ce_xai,  attr_t1ce,  "IG · T1ce"),
    (flair_xai, cam_flair_up, "GradCAM · FLAIR enc"),
    (t1ce_xai,  cam_t1ce_up,  "GradCAM · T1ce enc"),
]
for ax, (base_img, attr, title) in zip(axes[1], attr_row):
    ax.imshow(base_img.squeeze().detach().cpu().numpy(), cmap="gray")
    ax.imshow(normalize_attr(attr), cmap="hot", alpha=0.5)
    ax.set_title(title); ax.axis("off")

plt.suptitle("Segmentation XAI Panel — Row 1: Inputs | Row 2: Attributions", fontsize=13)
plt.tight_layout(); plt.show()

# %% [markdown]
# ---
# <a id="sec7"></a>
# ## Section 7 — Clinical Validation Framework
# 
# A high-quality XAI map must satisfy four axes:
# 
# | Axis | Question | How to Assess |
# |------|----------|---------------|
# | **Faithfulness** | Does the attribution reflect what the model actually uses? | Insertion/deletion curves, AOPC metric |
# | **Plausibility** | Does it align with clinical domain knowledge? | Expert evaluation, annotation overlap (Dice) |
# | **Stability** | Do small input perturbations change the attribution? | Sensitivity analysis (Pearson r > 0.95 = stable) |
# | **Cross-Modal** | Are importance scores distributed meaningfully across modalities? | Modality importance ratio pie chart |
# 
# > ⚠️ XAI maps are **explanations of model behavior**, not ground-truth clinical markers. A model can be right for the wrong reason — always pair XAI analysis with model performance metrics.

# %%
# [LIVE] Stability / Sensitivity Test — add noise and re-compute IG
from scipy.stats import pearsonr

def stability_test(model, x1, x2, ig_method, noise_std=0.01, n_steps=50):
    """Compute Pearson r between clean and noisy IG attribution maps."""
    noisy_x1 = (x1 + noise_std * torch.randn_like(x1)).requires_grad_(True)
    noisy_x2 = (x2 + noise_std * torch.randn_like(x2)).requires_grad_(True)
    attr_clean1, _ = ig_method.attribute(
        inputs=(x1.detach().requires_grad_(True), x2.detach().requires_grad_(True)),
        baselines=(torch.zeros_like(x1), torch.zeros_like(x2)),
        target=0, n_steps=n_steps,
    )
    attr_noisy1, _ = ig_method.attribute(
        inputs=(noisy_x1, noisy_x2),
        baselines=(torch.zeros_like(noisy_x1), torch.zeros_like(noisy_x2)),
        target=0, n_steps=n_steps,
    )
    r, _ = pearsonr(
        attr_clean1.flatten().detach().numpy(),
        attr_noisy1.flatten().detach().numpy(),
    )
    return r


# Segmentation stability (FLAIR modality)
r_seg = stability_test(seg_xai_model, flair_xai.cpu(), t1ce_xai.cpu(), ig_seg, noise_std=0.01)
print(f"Segmentation IG stability (Pearson r): {r_seg:.4f}  [ideal: > 0.95]")

# Regression stability (T1 modality)
r_reg = stability_test(reg_model, t1_xai.cpu(), t2_xai.cpu(), ig_reg, noise_std=0.01)
print(f"Regression   IG stability (Pearson r): {r_reg:.4f}  [ideal: > 0.95]")

# %%
import pandas as pd

summary_data = [
    # Task A — Classification
    {"Task": "Classification", "Method": "Integrated Gradients", "Runtime": "Medium", "Stability": "High", "Spatial Res.": "Full", "Multi-Input": "✓"},
    {"Task": "Classification", "Method": "DeepLIFT",             "Runtime": "Fast",   "Stability": "High", "Spatial Res.": "Full", "Multi-Input": "✓"},
    {"Task": "Classification", "Method": "GradientSHAP",         "Runtime": "Slow",   "Stability": "Medium","Spatial Res.": "Full", "Multi-Input": "✓"},
    {"Task": "Classification", "Method": "LayerGradCAM",         "Runtime": "Fast",   "Stability": "Medium","Spatial Res.": "Low (layer)", "Multi-Input": "Image only"},
    {"Task": "Classification", "Method": "Occlusion",            "Runtime": "Very slow","Stability":"High","Spatial Res.": "Patch-level","Multi-Input": "✓"},
    # Task B — Regression
    {"Task": "Regression",     "Method": "Integrated Gradients", "Runtime": "Medium", "Stability": "High", "Spatial Res.": "Full", "Multi-Input": "✓"},
    {"Task": "Regression",     "Method": "DeepLIFT",             "Runtime": "Fast",   "Stability": "High", "Spatial Res.": "Full", "Multi-Input": "✓"},
    {"Task": "Regression",     "Method": "Saliency",             "Runtime": "Fast",   "Stability": "Low",  "Spatial Res.": "Full", "Multi-Input": "✓"},
    {"Task": "Regression",     "Method": "Feature Ablation",     "Runtime": "Slow",   "Stability": "High", "Spatial Res.": "Modality-level","Multi-Input": "✓"},
    # Task C — Segmentation
    {"Task": "Segmentation",   "Method": "IG + SegWrapper",      "Runtime": "Medium", "Stability": "High", "Spatial Res.": "Full", "Multi-Input": "✓"},
    {"Task": "Segmentation",   "Method": "LayerGradCAM (dual)",  "Runtime": "Fast",   "Stability": "Medium","Spatial Res.": "Low (layer)","Multi-Input": "✓ (per branch)"},
]

df = pd.DataFrame(summary_data)
display(df.style.set_caption("XAI Method Comparison Across All Three Tasks"))
print(df.to_string(index=False))

# %% [markdown]
# ---
# 
# ## Key Takeaways
# 
# ### 1 · XAI Taxonomy Mastery
# You covered all three families: **gradient-based** (IG, DeepLIFT, GradSHAP, GradCAM), **perturbation-based** (Occlusion, Feature Ablation), and know where attention-based fits.
# 
# ### 2 · Multi-Modal Fusion Analysis
# The **modality importance ratio** (pie chart from IG abs-mean) is a powerful clinical communication tool: it quantifies *which imaging channel drove the decision* in plain language.
# 
# ### 3 · Captum Proficiency — Three Key Patterns
# - **Tuple-input API:** `ig.attribute(inputs=(x1, x2), baselines=(b1, b2))`
# - **Wrapper pattern:** `MultiInputWrapper` and `SegReductionWrapper` for Captum compatibility
# - **Segmentation reduction:** collapse `(B,1,H,W)→(B,1)` before attribution
# 
# ### 4 · Clinical Validation — Four Axes
# | Axis | Quick Test |
# |------|-----------|
# | Faithfulness | Does removing high-attribution regions drop confidence? |
# | Plausibility | Does the heatmap match the planted signal region? (Dice overlap) |
# | Stability | Pearson r > 0.95 between clean and noisy attribution maps |
# | Cross-Modal | Modality importance ratio consistent with known data structure |
# 
# > ⚠️ **Warning:** XAI maps explain *model behavior*, not clinical ground truth. A perfectly faithful explanation of a poorly trained model is still clinically useless.
# 
# ---
# 
# ## Next Steps & Extensions
# 
# - **Real data (v0.6):** Replace dummy generators with SIIM-ISIC (classification), OSIC (regression), LGG MRI (segmentation) — all available on Kaggle with drop-in compatible loaders
# - **Stronger encoders:** ResNet-18 / EfficientNet-B0 frozen backbone + fine-tuned fusion head
# - **Attention-based XAI:** Transformer cross-attention maps, DINO self-supervised features
# - **Captum Insights:** Interactive dashboard for exploratory attribution analysis
# - **AOPC / insertion-deletion curves:** Quantitative faithfulness benchmarks


