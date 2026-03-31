# TikZ Figures for Multi-Modal XAI Tutorial

This folder contains all TikZ/LaTeX figures for the Multi-Modal XAI tutorial.

## Files

- **common.tex** — Shared styles, colors, and commands (included by all figures)
- **captum_api_cheatsheet.tex** — Visual guide to Captum API for multi-modal models
- **architecture_task_a.tex** — Classification architecture (Image + Tabular)
- **architecture_task_b.tex** — Regression architecture (T1 + T2 images)
- **architecture_task_c.tex** — Segmentation architecture (FLAIR + T1ce dual-encoder U-Net)

## Compilation

### Requirements
- LaTeX distribution (TeX Live, MiKTeX, or MacTeX)
- Required packages: `tikz`, `xcolor`, `amsmath`, `amssymb`, and TikZ libraries

### Compile individual figures

```bash
pdflatex captum_api_cheatsheet.tex
pdflatex architecture_task_a.tex
pdflatex architecture_task_b.tex
pdflatex architecture_task_c.tex
```

### Compile all figures (PowerShell)

```powershell
Get-ChildItem -Filter "*.tex" -Exclude "common.tex" | ForEach-Object {
    pdflatex $_.Name
}
```

### Compile all figures (Bash)

```bash
for file in *.tex; do
    if [ "$file" != "common.tex" ]; then
        pdflatex "$file"
    fi
done
```

## Usage in Notebook

To include these figures in the Jupyter notebook, convert PDFs to PNG:

```bash
# Using ImageMagick
convert -density 300 captum_api_cheatsheet.pdf -quality 100 captum_api_cheatsheet.png

# Or using Ghostscript
gs -dNOPAUSE -dBATCH -sDEVICE=png16m -r300 -sOutputFile=captum_api_cheatsheet.png captum_api_cheatsheet.pdf
```

Then reference in markdown cells:
```markdown
![Captum API Cheatsheet](tikz_figures/captum_api_cheatsheet.png)
```

## Color Scheme

- **Medical Blue** (#2980B9) — Primary imaging/modality colors
- **Medical Red** (#E74C3C) — XAI annotations and alerts
- **Medical Green** (#27AE60) — Success/outputs
- **Medical Orange** (#E67E22) — Tabular data
- **Medical Purple** (#8E44AD) — Fusion/attention elements

## Author

Rachid ZEGHLACHE — AI Researcher
