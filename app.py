import os
import time
import tempfile
import traceback

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import streamlit as st
import torch

from monai.networks.nets import SegResNet
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, NormalizeIntensityd, EnsureTyped
)
from monai.metrics import DiceMetric

# ============================================================
# CONFIG
# ============================================================
MODEL_PATH = "best_segresnet_brats_single.pth"
MODEL_VERSION = "segresnet-brats-v1"
ROI_SIZE = (96, 96, 96)
INIT_FILTERS = 16
DROPOUT_PROB = 0.2
SW_BATCH_SIZE = 4
MAX_UPLOAD_MB = 300  # guardrail for Streamlit Cloud's limited RAM

st.set_page_config(page_title="MRI Lesion Segmentation", layout="wide", page_icon="🧠")

# ============================================================
# SESSION STATE
# ============================================================
if "result" not in st.session_state:
    st.session_state.result = None  # holds everything needed to re-render without re-running inference

# ============================================================
# SIDEBAR - about / config / disclaimer
# ============================================================
with st.sidebar:
    st.header("About this tool")
    st.markdown(
        f"""
**Model:** SegResNet ({MODEL_VERSION})
**Training data:** BraTS-style single-channel FLAIR
**Task:** Binary lesion segmentation
**ROI / patch size:** {ROI_SIZE}
        """
    )
    st.divider()
    st.subheader("Display settings")
    overlay_alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.5, 0.05)
    show_prob_map = st.checkbox("Show raw probability map instead of binary mask", value=False)
    prob_threshold = st.slider(
        "Segmentation threshold", 0.05, 0.95, 0.5, 0.05,
        disabled=show_prob_map,
        help="Voxels with predicted probability above this value are labeled as lesion.",
    )
    st.divider()
    st.caption(
        "⚠️ **Research / educational use only.** This tool is not a medical device "
        "and has not been validated for clinical decision-making. Do not use it to "
        "diagnose, treat, or make any medical decision. Always consult a qualified "
        "radiologist or clinician."
    )

st.title("🧠 MRI Lesion Segmentation")
st.write("Upload a single FLAIR MRI scan to automatically segment abnormal (lesion) tissue.")
st.info(
    "⚠️ This is a research demo, not a diagnostic tool. Predictions may be wrong. "
    "Do not use for clinical decisions.",
    icon="⚠️",
)

# ============================================================
# LOAD MODEL (cached so it only loads once per session, not per click)
# ============================================================
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SegResNet(
        spatial_dims=3, in_channels=1, out_channels=1,
        init_filters=INIT_FILTERS, dropout_prob=DROPOUT_PROB,
    ).to(device)

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file not found at '{MODEL_PATH}'. Make sure it's committed to your "
            f"GitHub repo in the same folder as app.py."
        )
        st.stop()

    try:
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        st.error(f"Failed to load model weights: {e}")
        st.stop()

    model.eval()
    return model, device


model, device = load_model()

if device.type == "cpu":
    st.sidebar.warning("Running on CPU — inference may take 30–90s per scan.", icon="⏱️")

# ============================================================
# PREPROCESSING - matches the val_transforms used in training
# ============================================================
preprocess = Compose([
    LoadImaged(keys=["image"], allow_missing_keys=True),
    EnsureChannelFirstd(keys=["image"], allow_missing_keys=True),
    Orientationd(keys=["image"], axcodes="RAS", allow_missing_keys=True),
    Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear", allow_missing_keys=True),
    NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True, allow_missing_keys=True),
    EnsureTyped(keys=["image"], allow_missing_keys=True),
])

label_preprocess = Compose([
    LoadImaged(keys=["label"], allow_missing_keys=True),
    EnsureChannelFirstd(keys=["label"], allow_missing_keys=True),
    Orientationd(keys=["label"], axcodes="RAS", allow_missing_keys=True),
    Spacingd(keys=["label"], pixdim=(1.0, 1.0, 1.0), mode="nearest", allow_missing_keys=True),
    EnsureTyped(keys=["label"], allow_missing_keys=True),
])


def cleanup(*paths):
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.unlink(p)
        except OSError:
            pass


# ============================================================
# UI - file upload
# ============================================================
col1, col2 = st.columns(2)
with col1:
    flair_file = st.file_uploader("FLAIR MRI scan (.nii or .nii.gz)", type=["nii", "gz"])
with col2:
    gt_file = st.file_uploader(
        "Optional: Ground truth mask (.nii or .nii.gz) — to compute Dice", type=["nii", "gz"]
    )

run_button = st.button("Run Segmentation", type="primary", disabled=(flair_file is None))

# ============================================================
# INFERENCE (runs once per click, result cached in session_state)
# ============================================================
if run_button and flair_file is not None:
    if flair_file.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File is larger than the {MAX_UPLOAD_MB}MB limit for this demo.")
        st.stop()

    flair_path, gt_path = None, None
    try:
        progress = st.progress(0, text="Saving upload...")

        suffix = ".nii.gz" if flair_file.name.endswith(".gz") else ".nii"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(flair_file.read())
            flair_path = tmp.name

        progress.progress(20, text="Preprocessing scan...")
        try:
            processed = preprocess({"image": flair_path})
        except Exception:
            st.error(
                "Could not read or preprocess the uploaded file. Make sure it's a valid, "
                "uncorrupted 3D NIfTI (.nii/.nii.gz) FLAIR scan."
            )
            st.stop()

        image_tensor = processed["image"]
        if image_tensor.ndim != 4:
            st.error("Uploaded scan doesn't look like a valid 3D volume after preprocessing.")
            st.stop()
        image_tensor = image_tensor.unsqueeze(0).to(device)

        progress.progress(45, text="Running inference (this can take a minute on CPU)...")
        t0 = time.time()
        try:
            with torch.no_grad():
                logits = sliding_window_inference(
                    image_tensor, ROI_SIZE, SW_BATCH_SIZE, model, overlap=0.5
                )
                probs = logits.sigmoid()
                pred = (probs > prob_threshold).float()
        except torch.cuda.OutOfMemoryError:
            st.error("GPU ran out of memory on this volume. Try a smaller scan or restart the app.")
            st.stop()
        except Exception:
            st.error("Inference failed unexpectedly. See details below.")
            st.exception(traceback.format_exc())
            st.stop()
        inference_seconds = time.time() - t0

        img_np = image_tensor.cpu().numpy()[0, 0]
        pred_np = pred.cpu().numpy()[0, 0]
        prob_np = probs.cpu().numpy()[0, 0]

        # voxel volume in mm^3 (scan was resampled to 1mm isotropic spacing)
        pixdim = processed["image"].pixdim if hasattr(processed["image"], "pixdim") else (1.0, 1.0, 1.0)
        try:
            voxel_vol_mm3 = float(np.prod(pixdim[:3]))
        except Exception:
            voxel_vol_mm3 = 1.0
        lesion_voxels = int(pred_np.sum())
        lesion_vol_cm3 = (lesion_voxels * voxel_vol_mm3) / 1000.0

        progress.progress(80, text="Preparing outputs...")

        # ---- optional ground truth / Dice ----
        dice_score, gt_np = None, None
        if gt_file is not None:
            gt_suffix = ".nii.gz" if gt_file.name.endswith(".gz") else ".nii"
            with tempfile.NamedTemporaryFile(delete=False, suffix=gt_suffix) as tmp_gt:
                tmp_gt.write(gt_file.read())
                gt_path = tmp_gt.name
            try:
                gt_processed = label_preprocess({"label": gt_path})
                gt_tensor = gt_processed["label"].unsqueeze(0).to(device)
                gt_bin = (gt_tensor > 0).float()

                if gt_bin.shape != pred.shape:
                    st.warning(
                        "Ground truth mask shape doesn't match the prediction after "
                        "resampling — skipping Dice computation."
                    )
                else:
                    dice_metric = DiceMetric(include_background=False, reduction="mean")
                    dice_metric(y_pred=pred, y=gt_bin)
                    dice_score = dice_metric.aggregate().item()
                    dice_metric.reset()
                    gt_np = gt_bin.cpu().numpy()[0, 0]
            except Exception:
                st.warning("Could not process the ground truth file — skipping Dice computation.")

        # ---- affine for saving the mask, then clean up input tempfiles ----
        affine = nib.load(flair_path).affine

        st.session_state.result = {
            "img_np": img_np,
            "pred_np": pred_np,
            "prob_np": prob_np,
            "gt_np": gt_np,
            "dice_score": dice_score,
            "affine": affine,
            "lesion_vol_cm3": lesion_vol_cm3,
            "lesion_voxels": lesion_voxels,
            "inference_seconds": inference_seconds,
            "device": device.type,
        }
        progress.progress(100, text="Done.")
        progress.empty()

    finally:
        cleanup(flair_path, gt_path)

# ============================================================
# RENDER RESULTS (re-runs on every widget interaction, but reuses cached result — no re-inference)
# ============================================================
result = st.session_state.result

if result is not None:
    st.success("Segmentation complete.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Lesion volume", f"{result['lesion_vol_cm3']:.2f} cm³")
    m2.metric("Inference time", f"{result['inference_seconds']:.1f} s ({result['device'].upper()})")
    if result["dice_score"] is not None:
        m3.metric("Dice vs. ground truth", f"{result['dice_score']:.4f}")
    else:
        m3.metric("Ground truth", "not provided")

    if result["lesion_voxels"] == 0:
        st.warning("No lesion voxels were detected above the current threshold. Try lowering the "
                    "segmentation threshold in the sidebar.")

    img_np, pred_np, gt_np, prob_np = (
        result["img_np"], result["pred_np"], result["gt_np"], result["prob_np"]
    )
    overlay_np = prob_np if show_prob_map else pred_np
    overlay_cmap = "Reds"

    tab_axial, tab_coronal, tab_sagittal = st.tabs(["Axial", "Coronal", "Sagittal"])

    def render_view(tab, axis_len, get_slice, label):
        with tab:
            idx = st.slider(f"{label} slice", 0, axis_len - 1, axis_len // 2, key=f"slice_{label}")
            base, ov, gt = get_slice(idx)
            n_panels = 3 if gt_np is not None else 2
            fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))

            axes[0].imshow(base.T, cmap="gray", origin="lower")
            axes[0].set_title("FLAIR")
            axes[0].axis("off")

            if gt_np is not None:
                axes[1].imshow(base.T, cmap="gray", origin="lower")
                axes[1].imshow(gt.T, cmap="Greens", alpha=overlay_alpha, origin="lower")
                axes[1].set_title("Ground Truth")
                axes[1].axis("off")
                pred_ax = axes[2]
            else:
                pred_ax = axes[1]

            pred_ax.imshow(base.T, cmap="gray", origin="lower")
            pred_ax.imshow(ov.T, cmap=overlay_cmap, alpha=overlay_alpha, origin="lower",
                           vmin=0, vmax=1)
            pred_ax.set_title("Probability map" if show_prob_map else "AI Prediction")
            pred_ax.axis("off")

            st.pyplot(fig)
            plt.close(fig)

    render_view(
        tab_axial, img_np.shape[2],
        lambda i: (img_np[:, :, i], overlay_np[:, :, i], gt_np[:, :, i] if gt_np is not None else None),
        "Axial",
    )
    render_view(
        tab_coronal, img_np.shape[1],
        lambda i: (img_np[:, i, :], overlay_np[:, i, :], gt_np[:, i, :] if gt_np is not None else None),
        "Coronal",
    )
    render_view(
        tab_sagittal, img_np.shape[0],
        lambda i: (img_np[i, :, :], overlay_np[i, :, :], gt_np[i, :, :] if gt_np is not None else None),
        "Sagittal",
    )

    # ---- Download predicted mask ----
    st.divider()
    try:
        pred_nifti = nib.Nifti1Image(result["pred_np"].astype(np.uint8), result["affine"])
        out_path = os.path.join(tempfile.gettempdir(), "predicted_mask.nii.gz")
        nib.save(pred_nifti, out_path)
        with open(out_path, "rb") as f:
            st.download_button(
                label="Download Predicted Mask (.nii.gz)",
                data=f,
                file_name="predicted_lesion_mask.nii.gz",
                mime="application/gzip",
            )
        cleanup(out_path)
    except Exception:
        st.warning("Could not prepare the mask file for download.")

elif flair_file is None:
    st.info("Upload a FLAIR scan above to get started.")
