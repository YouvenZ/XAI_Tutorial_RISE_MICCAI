# compile_all_figures.ps1
# Compiles all TikZ figures to PDF and PNG

Write-Host "=== Compiling TikZ Figures to PDF and PNG ===" -ForegroundColor Cyan

$figures = @(
    "xai_introduction_part1.tex",
    "xai_introduction_part2.tex",
    "ig_intuition_part1.tex",
    "ig_intuition_part2.tex",
    "occlusion_intuition_part1.tex",
    "occlusion_intuition_part2.tex",
    "captum_api_cheatsheet_part1.tex",
    "captum_api_cheatsheet_part2.tex",
    "architecture_task_a.tex",
    "architecture_task_b.tex",
    "architecture_task_c.tex"
)

$successCount = 0

foreach ($fig in $figures) {
    Write-Host ""
    Write-Host "Compiling $fig..." -ForegroundColor Yellow
    
    # Compile to PDF
    pdflatex -interaction=nonstopmode $fig | Out-Null
    
    if ($LASTEXITCODE -eq 0) {
        $basename = [System.IO.Path]::GetFileNameWithoutExtension($fig)
        Write-Host "  [OK] PDF created: ${basename}.pdf" -ForegroundColor Green
        $successCount++
    } else {
        Write-Host "  [ERROR] PDF compilation failed" -ForegroundColor Red
    }
}

# Clean up auxiliary files
Write-Host ""
Write-Host "Cleaning up auxiliary files..." -ForegroundColor Yellow
Remove-Item *.aux, *.log, *.out -ErrorAction SilentlyContinue

# Convert all PDFs to PNG using Python
if ($successCount -gt 0) {
    Write-Host ""
    Write-Host "Converting PDFs to PNG format..." -ForegroundColor Cyan
    python convert_pdf_to_png.py
}

Write-Host ""
Write-Host "Done! Generated $successCount PDF files." -ForegroundColor Green
