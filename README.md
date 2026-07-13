# MRI Lesion Segmentation

A Streamlit app that runs a 3D SegResNet (MONAI) over an uploaded FLAIR MRI
scan and returns a lesion segmentation mask, volume estimate, and optional
Dice score against a ground-truth mask.

⚠️ **Research / educational use only.** This is not a medical device and has
not been validated for clinical use. Do not use it to diagnose, treat, or
make any medical decision.

## Features
- Upload a FLAIR scan (`.nii` / `.nii.gz`) and get a binary lesion mask
- Optional ground-truth upload to compute Dice score
- Axial / coronal / sagittal views with an overlay opacity slider
- Adjustable segmentation threshold, or view the raw probability map
- Lesion volume in cm³ and inference time reported
- Download the predicted mask as a NIfTI file
- Input scans are processed in a temp file and deleted immediately after use

## Running locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

Place the trained weights file (`best_segresnet_brats_single.pth`) in the
same directory as `app.py` before running.

## Deploying on Streamlit Community Cloud
1. Push this repo (including the `.pth` weights file, ~18MB) to GitHub.
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) pointing at `app.py`.
3. Note: the free tier has ~1GB RAM. Sliding-window inference on a full 3D
   volume can be memory-hungry — if you hit OOM errors, reduce `ROI_SIZE`
   or `SW_BATCH_SIZE` in `app.py`, or upgrade your Streamlit Cloud resources.

## Model
- Architecture: MONAI `SegResNet`, single output channel, sigmoid threshold
- Training data: BraTS-style single-channel FLAIR volumes
- Preprocessing: reorient to RAS, resample to 1mm isotropic spacing,
  per-channel intensity normalization (identical to training-time
  `val_transforms`)

## Known limitations
- Trained on a single modality (FLAIR) and a specific training distribution;
  performance on out-of-distribution scanners/protocols is unverified.
- No uncertainty calibration beyond the raw sigmoid output.
- Not tested against adversarial or malformed NIfTI files beyond basic
  shape/error handling.
