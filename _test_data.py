"""Quick validation of all npz files."""
import numpy as np, pathlib, pandas as pd
D = pathlib.Path("data")

# CLS
d = np.load(D / "cls_images.npz"); assert "images" in d; img = d["images"]; print(f"cls_images: {img.shape}")
d = np.load(D / "cls_tabular.npz"); assert "tabular" in d and "labels" in d; print(f"cls_tabular: {d['tabular'].shape}, labels: {d['labels'].shape}")
df = pd.read_csv(D / "cls_metadata.csv"); print(f"cls_metadata: {df.shape}")
d = np.load(D / "cls_xai_images.npz"); assert "images" in d; print(f"cls_xai_images: {d['images'].shape}")
d = np.load(D / "cls_xai_tabular.npz"); assert "tabular" in d and "labels" in d; print(f"cls_xai_tabular: {d['tabular'].shape}")

# REG
d = np.load(D / "reg_t1.npz"); assert "t1" in d; print(f"reg_t1: {d['t1'].shape}")
d = np.load(D / "reg_t2.npz"); assert "t2" in d; print(f"reg_t2: {d['t2'].shape}")
d = np.load(D / "reg_scores.npz"); assert "scores" in d; print(f"reg_scores: {d['scores'].shape}")
d = np.load(D / "reg_xai_t1.npz"); assert "t1" in d; print(f"reg_xai_t1: {d['t1'].shape}")
d = np.load(D / "reg_xai_t2.npz"); assert "t2" in d; print(f"reg_xai_t2: {d['t2'].shape}")
d = np.load(D / "reg_xai_scores.npz"); assert "scores" in d; print(f"reg_xai_scores: {d['scores'].shape}")

# SEG
d = np.load(D / "seg_flair.npz"); assert "flair" in d; print(f"seg_flair: {d['flair'].shape}")
d = np.load(D / "seg_t1ce.npz"); assert "t1ce" in d; print(f"seg_t1ce: {d['t1ce'].shape}")
d = np.load(D / "seg_masks.npz"); assert "masks" in d; print(f"seg_masks: {d['masks'].shape}")
d = np.load(D / "seg_xai_flair.npz"); assert "flair" in d; print(f"seg_xai_flair: {d['flair'].shape}")
d = np.load(D / "seg_xai_t1ce.npz"); assert "t1ce" in d; print(f"seg_xai_t1ce: {d['t1ce'].shape}")
d = np.load(D / "seg_xai_masks.npz"); assert "masks" in d; print(f"seg_xai_masks: {d['masks'].shape}")

print("\n=== ALL ASSERTIONS PASSED ===")
