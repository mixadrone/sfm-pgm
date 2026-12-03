# Native Windows setup script using uv + Python 3.10 + CUDA 12.1 PyTorch
$ErrorActionPreference = "Stop"

Set-Location (Split-Path -Parent $PSScriptRoot)

Write-Host "==> [1/4] Initializing git submodules..." -ForegroundColor Cyan
git -c submodule."imcui/third_party/FlexGlue".update=none submodule update --init --recursive --force

Write-Host "==> [2/4] Creating Python 3.10 virtual environment (.venv) with uv..." -ForegroundColor Cyan
uv venv .venv --python 3.10 --allow-existing

Write-Host "==> [3/4] Installing PyTorch + TorchVision (CUDA 12.1)..." -ForegroundColor Cyan
uv pip install --python .venv\Scripts\python.exe `
    torch==2.4.1 torchvision==0.19.1 `
    --index-url https://download.pytorch.org/whl/cu121

Write-Host "==> [4/4] Installing sfm-bench and imcui (--no-deps to skip Gradio/Ray/Linux wheels)..." -ForegroundColor Cyan
uv pip install --python .venv\Scripts\python.exe -e .
uv pip install --python .venv\Scripts\python.exe --no-deps -e third_party\image-matching-webui

Write-Host "`nSetup complete! Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
Write-Host "Smoke test: .\.venv\Scripts\python.exe -m sfm_bench list-matchers" -ForegroundColor Green
