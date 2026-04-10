# Dataset Setup

## Recommended Sources (Priority Order)

1. MSD Task07 Pancreas (tumor-aware source, highest priority)
2. Kaggle Pancreas-CT mirror (TCIA anatomy source)
3. Kaggle Pancrease CT Segmentation (2D prototyping source)
4. Hugging Face Pancreas-CT mirror (metadata + alternate access)

## Where to Place Downloaded Data

Use this exact raw layout:

```text
data/
  raw/
    msd_task07/
      Task07_Pancreas/
    kaggle_pancreas_ct/
    kaggle_pancreas_seg/
    hf_pancreas_ct/
```

Processed training-ready data should go here:

```text
data/
  images/
  splits/
    train.csv
    val.csv
    test.csv
```

## One-Command Downloader

From project root (PowerShell):

```powershell
.\scripts\download_datasets.ps1
```

This script downloads:

- `salihayesilyurt/pancreas-ct` into `data/raw/kaggle_pancreas_ct`
- `nandeeshhu/pancrease-ct-segmenatation` into `data/raw/kaggle_pancreas_seg`
- `Angelou0516/pancreas-ct` into `data/raw/hf_pancreas_ct`

MSD Task07 Pancreas must be downloaded manually and extracted into:

- `data/raw/msd_task07/Task07_Pancreas`

## CLI Prerequisites

Kaggle token required:

1. Create token at `https://www.kaggle.com/settings`.
2. Save `kaggle.json` to `%USERPROFILE%/.kaggle/kaggle.json`.

Optional Hugging Face login (for gated resources):

```powershell
.\.venv\Scripts\hf.exe auth login
```

## Expected Local Layout

```text
data/
  images/
    ...png or ...jpg
  splits/
    train.csv
    val.csv
    test.csv
```

## CSV Format

Each split CSV must contain:

- `image_path`: relative path from `data/images`
- `label`: `0` for Normal, `1` for Suspicious

Example:

```csv
image_path,label
patient_001/slice_010.png,0
patient_002/slice_034.png,1
```

## Important Rules

- Split by patient, never by slice.
- Keep preprocessing consistent between training and mobile inference.
- Do not upload patient-identifiable data into the repository.
- Keep all original downloads in `data/raw`; only training inputs go to `data/images`.
