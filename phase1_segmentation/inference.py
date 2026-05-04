#!/usr/bin/env python3
# =============================================================
# FILE: generate_semantic_predictions.py
#
# PURPOSE:
#   Run semantic segmentation inference on the CARLA test RGB set
#   using the trained model checkpoint and save:
#     1) single-channel predicted label PNGs for Phase 2
#     2) color preview PNGs for quick inspection
#
# EXPECTED OUTPUT:
#   ~/Desktop/Vision_CBF/semantic_pred/test/<frame_id>.png
#   ~/Desktop/Vision_CBF/semantic_pred_preview/test/<frame_id>.png
#
# IMPORTANT:
#   This version remaps model outputs (0..8) back to the same
#   project/raw label space used by your dataset collector:
#
#     model 0 -> project 0
#     model 1 -> project 1
#     model 2 -> project 3
#     model 3 -> project 5
#     model 4 -> project 6
#     model 5 -> project 7
#     model 6 -> project 8
#     model 7 -> project 9
#     model 8 -> project 10
#
#   It also resizes:
#     original RGB -> model input size (768x512)
#     predicted labels -> original image size
# =============================================================

from pathlib import Path
import cv2
import numpy as np
import torch
from torch.serialization import add_safe_globals
from torchvision.models.segmentation import deeplabv3_resnet101


# ── PATH CONFIG ───────────────────────────────────────────────
HOME_DIR = Path.home()
PROJECT_ROOT = HOME_DIR / "Desktop" / "Vision_CBF"

DATASET_ROOT = PROJECT_ROOT / "carla_dataset_test_final"
CHECKPOINT_PATH = PROJECT_ROOT / "best_model.pth"

SPLIT = "test"

RGB_DIR = DATASET_ROOT / SPLIT / "rgb"

OUTPUT_LABEL_DIR = PROJECT_ROOT / "semantic_pred" / SPLIT
OUTPUT_PREVIEW_DIR = PROJECT_ROOT / "semantic_pred_preview" / SPLIT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── MODEL / DATA SETTINGS ─────────────────────────────────────
NUM_CLASSES = 9
MODEL_IMG_H = 512
MODEL_IMG_W = 768

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MODEL_CLASS_NAMES = [
    "unlabeled",
    "building",
    "wall/fence",
    "pole/sign",
    "road",
    "sidewalk",
    "vegetation",
    "vehicle",
    "sky",
]

# Model class index -> project/raw ID
MODEL_TO_PROJECT = [0, 1, 3, 5, 6, 7, 8, 9, 10]

assert len(MODEL_TO_PROJECT) == NUM_CLASSES

PROJECT_PALETTE = {
    0:  (0, 0, 0),
    1:  (70, 70, 70),
    3:  (102, 102, 156),
    5:  (153, 153, 153),
    6:  (255, 0, 0),
    7:  (0, 255, 255),
    8:  (35, 142, 107),
    9:  (0, 0, 255),
    10: (180, 130, 70),
}


def ensure_dirs():
    OUTPUT_LABEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def build_model(num_classes: int):
    model = deeplabv3_resnet101(
        weights=None,
        weights_backbone=None,
        aux_loss=True,
        num_classes=num_classes
    )
    return model


def load_checkpoint(model: torch.nn.Module, checkpoint_path: Path):
    add_safe_globals([np._core.multiarray.scalar, np.dtype])

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    print("Loaded checkpoint:", checkpoint_path)
    if isinstance(checkpoint, dict):
        print("Checkpoint keys:", list(checkpoint.keys()))
        if "epoch" in checkpoint:
            print("Epoch:", checkpoint["epoch"])
        if "miou" in checkpoint:
            print("mIoU:", checkpoint["miou"])

    if missing:
        print("Missing keys:", missing)
    if unexpected:
        print("Unexpected keys:", unexpected)

    return model


def preprocess_bgr_image(rgb_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    chw = np.transpose(rgb, (2, 0, 1))
    return torch.from_numpy(chw).float().unsqueeze(0)


def remap_model_to_project(pred_idx: np.ndarray) -> np.ndarray:
    out = np.zeros_like(pred_idx, dtype=np.uint8)
    for model_id, project_id in enumerate(MODEL_TO_PROJECT):
        out[pred_idx == model_id] = project_id
    return out


def colorize_project_labels(label_img: np.ndarray) -> np.ndarray:
    color = np.zeros((label_img.shape[0], label_img.shape[1], 3), dtype=np.uint8)
    for cls_id, bgr in PROJECT_PALETTE.items():
        color[label_img == cls_id] = bgr
    return color


def infer_one(model: torch.nn.Module, rgb_path: Path):
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError(f"Could not read image: {rgb_path}")

    orig_h, orig_w = rgb.shape[:2]

    rgb_model = cv2.resize(rgb, (MODEL_IMG_W, MODEL_IMG_H), interpolation=cv2.INTER_LINEAR)
    x = preprocess_bgr_image(rgb_model).to(DEVICE)

    with torch.no_grad():
        logits = model(x)["out"]
        pred_idx = torch.argmax(logits, dim=1)

    pred_idx = pred_idx.squeeze(0).cpu().numpy().astype(np.uint8)

    pred_idx_orig = cv2.resize(
        pred_idx,
        (orig_w, orig_h),
        interpolation=cv2.INTER_NEAREST
    ).astype(np.uint8)

    pred_project = remap_model_to_project(pred_idx_orig)
    pred_preview = colorize_project_labels(pred_project)

    return pred_project, pred_preview


def main():
    ensure_dirs()

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    if not RGB_DIR.exists():
        raise FileNotFoundError(f"RGB directory not found: {RGB_DIR}")

    frame_paths = sorted(RGB_DIR.glob("*.png"))
    if not frame_paths:
        raise RuntimeError(f"No PNG frames found in: {RGB_DIR}")

    print("=" * 72)
    print("Generating semantic predictions")
    print("=" * 72)
    print(f"Device                : {DEVICE}")
    print(f"Checkpoint            : {CHECKPOINT_PATH}")
    print(f"RGB input dir         : {RGB_DIR}")
    print(f"Output label dir      : {OUTPUT_LABEL_DIR}")
    print(f"Output preview dir    : {OUTPUT_PREVIEW_DIR}")
    print(f"Num frames            : {len(frame_paths)}")
    print(f"Num model classes     : {NUM_CLASSES}")
    print(f"Model input size      : {MODEL_IMG_W}x{MODEL_IMG_H}")
    print(f"Class names           : {MODEL_CLASS_NAMES}")
    print(f"Model->Project map    : {MODEL_TO_PROJECT}")
    print("=" * 72)

    model = build_model(NUM_CLASSES)
    model = load_checkpoint(model, CHECKPOINT_PATH)
    model.to(DEVICE)
    model.eval()

    failed = []

    for i, rgb_path in enumerate(frame_paths, start=1):
        frame_id = rgb_path.stem
        try:
            pred_labels, pred_preview = infer_one(model, rgb_path)

            out_label_path = OUTPUT_LABEL_DIR / f"{frame_id}.png"
            out_preview_path = OUTPUT_PREVIEW_DIR / f"{frame_id}.png"

            cv2.imwrite(str(out_label_path), pred_labels)
            cv2.imwrite(str(out_preview_path), pred_preview)

            if i <= 5:
                unique_ids = np.unique(pred_labels).tolist()
                print(f"[{i:04d}/{len(frame_paths):04d}] {frame_id} saved | unique project IDs: {unique_ids}")
            else:
                print(f"[{i:04d}/{len(frame_paths):04d}] {frame_id} saved")

        except Exception as e:
            failed.append((frame_id, str(e)))
            print(f"[{i:04d}/{len(frame_paths):04d}] {frame_id} FAILED | {e}")

    print("\n" + "=" * 72)
    print("INFERENCE COMPLETE")
    print("=" * 72)
    print(f"Saved labels   : {OUTPUT_LABEL_DIR}")
    print(f"Saved previews : {OUTPUT_PREVIEW_DIR}")
    print(f"Failed frames  : {len(failed)}")

    if failed:
        print("\nFailed frame details:")
        for frame_id, err in failed:
            print(f"  {frame_id}: {err}")


if __name__ == "__main__":
    main()
