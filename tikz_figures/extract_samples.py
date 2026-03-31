"""
Extract representative sample images from synthetic data for TikZ diagram embedding.
Uses PIL (Pillow) to avoid NumPy compatibility issues.
"""

import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def normalize_image(img):
    """Normalize image to 0-255 range."""
    img = img.astype(float)
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min) * 255
    return img.astype(np.uint8)

def save_medical_image(data, output_path, size=(64, 64)):
    """Save a medical image as grayscale PNG."""
    # Ensure 2D array
    if len(data.shape) == 1:
        side = int(np.sqrt(data.size))
        data = data.reshape(side,side)
    
    # Normalize to 0-255
    normalized = normalize_image(data)
    
    # Create PIL image
    img = Image.fromarray(normalized, mode='L')
    
    # Resize if needed
    if img.size != size:
        img = img.resize(size, Image.Resampling.LANCZOS)
    
    img.save(output_path)

def create_overlay_mask(background, mask, output_path, size=(64, 64)):
    """Create overlay visualization for segmentation."""
    # Ensure 2D arrays
    if len(background.shape) == 1:
        # Assuming square image
        side = int(np.sqrt(background.size))
        background = background.reshape(side, side)
    if len(mask.shape) == 1:
        side = int(np.sqrt(mask.size))
        mask = mask.reshape(side, side)
    
    # Normalize background
    bg_normalized = normalize_image(background)
    bg_img = Image.fromarray(bg_normalized, mode='L').convert('RGB')
    
    # Create red overlay for mask
    overlay = Image.new('RGB', (background.shape[1], background.shape[0]), color=(0, 0, 0))
    mask_norm = normalize_image(mask)
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            if mask[y, x] > 0:
                # Red with transparency based on intensity
                intensity = int(mask_norm[y, x])
                overlay.putpixel((x, y), (intensity, 0, 0))
    
    # Blend images
    result = Image.blend(bg_img, overlay, alpha=0.4)
    if result.size != size:
        result = result.resize(size, Image.Resampling.LANCZOS)
    result.save(output_path)

def create_tabular_preview(data, feature_names, output_path, size=(120, 64)):
    """Create a simple table visualization for tabular data."""
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("arial.ttf", 9)
        font_small = ImageFont.truetype("arial.ttf", 8)
    except:
        font = ImageFont.load_default()
        font_small = font
    
    # Draw title
    draw.text((3, 2), "EHR Data", fill='black', font=font)
    draw.line([(0, 14), (size[0], 14)], fill='gray', width=1)
    
    # Draw first 3 features
    y = 18
    n_features = min(3, len(data))
    for i in range(n_features):
        text = f"{feature_names[i][:8]}: {data[i]:.1f}"
        draw.text((3, y), text, fill='#4a4a4a', font=font_small)
        y += 12
    
    if len(data) > 3:
        draw.text((3, y), f"+{len(data)-3} more", fill='#888888', font=font_small)
    
    img.save(output_path)

def main():
    print("=" * 60)
    print("Extracting sample images for TikZ diagram embedding")
    print("=" * 60)
    
    data_dir = Path(__file__).parent.parent / 'data'
    output_dir = Path(__file__).parent / 'samples'
    output_dir.mkdir(exist_ok=True)
    
    print(f"\nData directory: {data_dir}")
    print(f"Output directory: {output_dir}\n")
    
    # ===== TASK A: Classification (CT + Tabular) =====
    print("Task A: Classification")
    print("-" * 40)
    
    cls_images = np.load(data_dir / 'cls_images.npz')['images']
    sample_ct = cls_images[0, 0]
    save_medical_image(sample_ct, output_dir / 'task_a_ct.png')
    print(f"✓ Saved: task_a_ct.png ({sample_ct.shape})")
    
    cls_tabular = np.load(data_dir / 'cls_tabular.npz')['tabular']
    sample_tabular = cls_tabular[0]
    feature_names = ['Age', 'BMI', 'BP', 'Glucose', 'Albumin', 'WBC', 
                     'RBC', 'Platelet', 'Creatin', 'BUN', 'AST', 'ALT']
    create_tabular_preview(sample_tabular, feature_names[:len(sample_tabular)],
                          output_dir / 'task_a_tabular.png')
    print(f"✓ Saved: task_a_tabular.png ({len(sample_tabular)} features)")
    
    # ===== TASK B: Regression (T1 + T2) =====
    print("\nTask B: Regression")
    print("-" * 40)
    
    reg_t1 = np.load(data_dir / 'reg_t1.npz')['t1']
    sample_t1 = reg_t1[0, 0]  # First sample, first channel (2D image)
    save_medical_image(sample_t1, output_dir / 'task_b_t1.png')
    print(f"✓ Saved: task_b_t1.png ({sample_t1.shape})")
    
    reg_t2 = np.load(data_dir / 'reg_t2.npz')['t2']
    sample_t2 = reg_t2[0, 0]  # First sample, first channel (2D image)
    save_medical_image(sample_t2, output_dir / 'task_b_t2.png')
    print(f"✓ Saved: task_b_t2.png ({sample_t2.shape})")
    
    # ===== TASK C: Segmentation (FLAIR + T1ce + Mask) =====
    print("\nTask C: Segmentation")
    print("-" * 40)
    
    seg_flair = np.load(data_dir / 'seg_flair.npz')['flair']
    sample_flair = seg_flair[0, 0]  # First sample, first channel
    save_medical_image(sample_flair, output_dir / 'task_c_flair.png')
    print(f"✓ Saved: task_c_flair.png ({sample_flair.shape})")
    
    seg_t1ce = np.load(data_dir / 'seg_t1ce.npz')['t1ce']
    sample_t1ce = seg_t1ce[0, 0]  # First sample, first channel
    save_medical_image(sample_t1ce, output_dir / 'task_c_t1ce.png')
    print(f"✓ Saved: task_c_t1ce.png ({sample_t1ce.shape})")
    
    seg_masks = np.load(data_dir / 'seg_masks.npz')['masks']
    sample_mask = seg_masks[0, 0]  # First sample, first channel
    create_overlay_mask(sample_flair, sample_mask, 
                       output_dir / 'task_c_mask.png')
    print(f"✓ Saved: task_c_mask.png (overlay visualization)")
    
    # ===== Summary =====
    print("\n" + "=" * 60)
    print("Sample extraction complete!")
    print("=" * 60)
    print(f"\nFiles created in: {output_dir}")
    
    print("\nGenerated files:")
    for img_file in sorted(output_dir.glob('*.png')):
        size_kb = img_file.stat().st_size / 1024
        print(f"  - {img_file.name:25s} ({size_kb:.1f} KB)")

if __name__ == "__main__":
    main()
