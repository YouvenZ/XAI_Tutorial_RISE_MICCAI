<#
.SYNOPSIS
    Generate a clean Jupyter notebook from the MyST Markdown source file.

.DESCRIPTION
    Uses jupytext (base conda env) to convert multi_modal_xai_tutorial.md
    into multi_modal_xai_tutorial.ipynb without executing any cells.

    Workflow:
        Edit  → multi_modal_xai_tutorial.md   (human-friendly source of truth)
        Build → ./generate_notebook.ps1
        Run   → open multi_modal_xai_tutorial.ipynb in JupyterLab / VS Code

.NOTES
    Requirements: base conda env must have jupytext >= 1.16
    Install:  conda run -n base pip install jupytext
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ── Paths ──────────────────────────────────────────────────────────────────────
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$MdFile    = Join-Path $ScriptDir "multi_modal_xai_tutorial.md"
$NbFile    = Join-Path $ScriptDir "multi_modal_xai_tutorial.ipynb"

# ── Validate source ────────────────────────────────────────────────────────────
if (-not (Test-Path $MdFile)) {
    Write-Error "Source file not found: $MdFile"
    exit 1
}

# ── Convert md → ipynb (no execution) ─────────────────────────────────────────
Write-Host ""
Write-Host "=== Generating notebook from markdown ===" -ForegroundColor Cyan
Write-Host "  Source : $MdFile"
Write-Host "  Output : $NbFile"
Write-Host ""

conda run -n base jupytext `
    --to notebook `
    --output "$NbFile" `
    "$MdFile"

if ($LASTEXITCODE -ne 0) {
    Write-Error "jupytext conversion failed (exit code $LASTEXITCODE)."
    exit $LASTEXITCODE
}

# ── Verify output ──────────────────────────────────────────────────────────────
if (-not (Test-Path $NbFile)) {
    Write-Error "Notebook not created. Check jupytext output above."
    exit 1
}

$NbSizeKB = [math]::Round((Get-Item $NbFile).Length / 1KB, 1)
Write-Host ""
Write-Host "=== Done ===" -ForegroundColor Green
Write-Host "  Notebook : $NbFile  ($NbSizeKB KB, no outputs - ready to run)"
Write-Host ""
Write-Host "Tip: to re-sync after editing the .md, just re-run this script."
Write-Host "Tip: to sync back from notebook edits -> jupytext --to myst <notebook.ipynb>"
