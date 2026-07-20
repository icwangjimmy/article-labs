param(
    [switch]$SkipModelDownload
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv-docling\Scripts\python.exe"
$DoclingTools = Join-Path $Root ".venv-docling\Scripts\docling-tools.exe"

Push-Location $Root
try {
    uv venv --python 3.12 .venv-docling
    uv pip install --python $Python `
        torch==2.11.0+cu128 torchvision==0.26.0+cu128 `
        --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python $Python -r requirements-docling.lock.txt
    uv pip install --python $Python -e . --no-deps

    if (-not $SkipModelDownload) {
        & $DoclingTools models download --output-dir models\docling
    }

    & $Python -c "import torch; print({'cuda': torch.cuda.is_available(), 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})"
    & $Python -m pytest -q
}
finally {
    Pop-Location
}
