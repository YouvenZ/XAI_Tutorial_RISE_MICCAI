"""One-shot patch: replace Section 4 generator code cell with loader cells."""
import pathlib

SRC = pathlib.Path("multi_modal_xai_tutorial.md")
lines = SRC.read_text(encoding="utf-8").splitlines(keepends=True)

# The giant generator cell: lines 276-630 (1-indexed) = indices 275-629
assert "```{code-cell}" in lines[275], f"Start mismatch: {lines[275]!r}"
assert lines[629].strip() == "```", f"End mismatch: {lines[629]!r}"

NEW_CELLS = r'''```{code-cell} ipython3
import subprocess, pathlib

DATA_DIR = pathlib.Path("data")

if not DATA_DIR.exists() or len(list(DATA_DIR.glob("*.npz"))) < 9:
    print("Running generate_dataset.py  (may take ~2 min on first run) ...")
    subprocess.check_call(
        [sys.executable, "generate_dataset.py",
         "--n", "300", "--seed", "42",
         "--xai_n", "30", "--xai_seed", "999",
         "--out_dir", str(DATA_DIR)],
    )
else:
    print(f"Data directory already populated ({len(list(DATA_DIR.glob('*')))} files). Skipping generation.")

# Verify files exist
expected = [
    "cls_images.npz", "cls_tabular.npz", "cls_metadata.csv", "cls_xai.npz",
    "reg_t1.npz", "reg_t2.npz", "reg_scores.npz", "reg_xai.npz",
    "seg_flair.npz", "seg_t1ce.npz", "seg_masks.npz", "seg_xai.npz",
]
for f in expected:
    assert (DATA_DIR / f).exists(), f"Missing: {f}"
print(f"All {len(expected)} data files verified in {DATA_DIR}/")
```

### 4.2 — Constants & helper functions (used throughout the notebook)

```{code-cell} ipython3
from scipy.ndimage import gaussian_filter, label as ndlabel

# -- Tissue & texture helpers (used by EDA visualisation cells) ----------------

def _smooth_noise(rng, shape, scale=0.04, sigma=2.0):
    """Low-frequency perlin-like noise via blurred random field."""
    raw = rng.normal(0, scale, shape).astype(np.float32)
    return gaussian_filter(raw, sigma=sigma)


def _circular_mask(img_size, cx, cy, r):
    y, x = np.ogrid[:img_size, :img_size]
    return ((x - cx)**2 + (y - cy)**2) <= r**2


def _ellipse_mask(img_size, cx, cy, rx, ry, angle_deg=0):
    """Rotated ellipse mask."""
    y, x = np.ogrid[:img_size, :img_size]
    cos_a = np.cos(np.radians(angle_deg))
    sin_a = np.sin(np.radians(angle_deg))
    xr = cos_a * (x - cx) + sin_a * (y - cy)
    yr = -sin_a * (x - cx) + cos_a * (y - cy)
    return (xr**2 / rx**2 + yr**2 / ry**2) <= 1.0


EHR_FEATURE_NAMES = [
    "Age", "PackYears", "SUVmax",
    "NoduleDiam_mm", "SpiculationIdx", "PleuraTether",
    "FEV1_pct", "BMI", "CRP_mgL",
    "FamilyHx", "SmokingStatus", "Gender"
]

IMG_SIZE = 128

print("Helper functions & constants defined.")
```
'''

patched = lines[:275] + [NEW_CELLS] + lines[630:]
SRC.write_text("".join(patched), encoding="utf-8")
print("Patch applied successfully.")
print(f"Old size: {len(lines)} lines  ->  New size: {len(''.join(patched).splitlines())} lines")
