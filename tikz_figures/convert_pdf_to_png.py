"""Convert all TikZ PDFs to PNG images for visual inspection."""
import sys
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    print("PyMuPDF not found. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "PyMuPDF"])
    import fitz

def convert_pdf_to_png(pdf_path, dpi=300):
    """Convert a PDF file to PNG with specified DPI."""
    pdf_path = Path(pdf_path)
    png_path = pdf_path.with_suffix('.png')
    
    # Open PDF
    doc = fitz.open(pdf_path)
    
    # Get first page (all our TikZ figures are single-page)
    page = doc[0]
    
    # Calculate zoom factor for desired DPI
    # PyMuPDF default is 72 DPI
    zoom = dpi / 72
    mat = fitz.Matrix(zoom, zoom)
    
    # Render page to pixmap
    pix = page.get_pixmap(matrix=mat, alpha=False)
    
    # Save as PNG
    pix.save(png_path)
    
    doc.close()
    
    return png_path, pix.width, pix.height, len(pix.samples) / 1024  # Size in KB

def main():
    """Convert all PDF files in current directory."""
    tikz_dir = Path(__file__).parent
    pdf_files = sorted(tikz_dir.glob('*.pdf'))
    
    if not pdf_files:
        print("No PDF files found.")
        return
    
    print(f"Converting {len(pdf_files)} PDF files to PNG at 300 DPI...\n")
    
    for pdf_file in pdf_files:
        try:
            png_path, width, height, size_kb = convert_pdf_to_png(pdf_file)
            print(f"✓ {pdf_file.name:30s} -> {png_path.name:30s} ({width}x{height} px, {size_kb:.0f} KB)")
        except Exception as e:
            print(f"✗ {pdf_file.name:30s} -> Error: {e}")
    
    print(f"\nConversion complete! {len(pdf_files)} PNG files created.")

if __name__ == "__main__":
    main()
