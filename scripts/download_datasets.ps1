$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $root '.venv\Scripts\python.exe'
$kaggleExe = Join-Path $root '.venv\Scripts\kaggle.exe'
$hfExe = Join-Path $root '.venv\Scripts\hf.exe'

if (-not (Test-Path $kaggleExe)) {
    throw "Kaggle CLI not found. Install deps first: .venv\\Scripts\\python.exe -m pip install -r requirements.txt kaggle"
}
if (-not (Test-Path $hfExe)) {
    throw "Hugging Face CLI not found. Install deps first: .venv\\Scripts\\python.exe -m pip install huggingface_hub datasets"
}

$rawDir = Join-Path $root 'data\raw'
$kagglePancreasCt = Join-Path $rawDir 'kaggle_pancreas_ct'
$kagglePancreasSeg = Join-Path $rawDir 'kaggle_pancreas_seg'
$hfPancreasCt = Join-Path $rawDir 'hf_pancreas_ct'
$msdDir = Join-Path $rawDir 'msd_task07'

New-Item -ItemType Directory -Force -Path $kagglePancreasCt | Out-Null
New-Item -ItemType Directory -Force -Path $kagglePancreasSeg | Out-Null
New-Item -ItemType Directory -Force -Path $hfPancreasCt | Out-Null
New-Item -ItemType Directory -Force -Path $msdDir | Out-Null

$kaggleToken = Join-Path $env:USERPROFILE '.kaggle\kaggle.json'
if (-not (Test-Path $kaggleToken)) {
    Write-Host "Missing Kaggle token at $kaggleToken"
    Write-Host "Create API token at https://www.kaggle.com/settings and place kaggle.json there."
    Write-Host "Skipping Kaggle downloads."
} else {
    Write-Host "Downloading Kaggle: salihayesilyurt/pancreas-ct"
    & $kaggleExe datasets download -d salihayesilyurt/pancreas-ct -p $kagglePancreasCt --unzip

    Write-Host "Downloading Kaggle: nandeeshhu/pancrease-ct-segmenatation"
    & $kaggleExe datasets download -d nandeeshhu/pancrease-ct-segmenatation -p $kagglePancreasSeg --unzip
}

Write-Host "Downloading Hugging Face dataset metadata/files: Angelou0516/pancreas-ct"
& $hfExe download Angelou0516/pancreas-ct --repo-type dataset --local-dir $hfPancreasCt

Write-Host "MSD Task07 Pancreas is not available via direct unauthenticated CLI in this script."
Write-Host "Download manually from Medical Segmentation Decathlon and extract into: $msdDir"
Write-Host "Expected decathlon folder name: Task07_Pancreas"

Write-Host "Download step complete."
Write-Host "Next: preprocess into data/images and create data/splits/*.csv"
