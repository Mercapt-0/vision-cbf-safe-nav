#!/usr/bin/env python3
# =============================================================
# FILE: phase2_metrics_analysis.py
#
# PURPOSE:
#   Compare Phase 2 outputs generated using:
#     - GT semantic input
#     - predicted semantic input
#
#   Computes:
#     - Safety decision accuracy
#     - Confusion matrix
#     - Precision / Recall / F1 for UNSAFE
#     - Mean IoU for:
#         * free-space masks
#         * strict corridor masks
#         * dynamic obstacle masks
#     - MAE for:
#         * available width
#         * nearest obstacle distance
#
#   Also generates:
#     - framewise comparison CSV
#     - text report
#     - bar plot for mean IoU metrics
#     - confusion matrix plot
#
# ASSUMED INPUT STRUCTURE:
#   phase2/<split>/carla_gt/...
#   phase2/<split>/model_pred/...
#
# USAGE:
#   python3 phase2_metrics_analysis.py
# =============================================================

from pathlib import Path
import csv
import math
import cv2
import numpy as np
import matplotlib.pyplot as plt


# ── PATH CONFIG ───────────────────────────────────────────────
HOME_DIR = Path.home()
PROJECT_ROOT = HOME_DIR / "Desktop" / "Vision_CBF"

PHASE2_ROOT = PROJECT_ROOT / "phase2"
SPLIT = "test"

GT_ROOT = PHASE2_ROOT / SPLIT / "carla_gt"
PRED_ROOT = PHASE2_ROOT / SPLIT / "model_pred"

GT_SUMMARY_CSV = GT_ROOT / "safety" / "metrics" / "summary.csv"
PRED_SUMMARY_CSV = PRED_ROOT / "safety" / "metrics" / "summary.csv"

OUTPUT_DIR = PHASE2_ROOT / SPLIT / "comparison_metrics"
OUTPUT_CSV = OUTPUT_DIR / "framewise_comparison.csv"
OUTPUT_TXT = OUTPUT_DIR / "metrics_report.txt"
OUTPUT_IOU_PLOT = OUTPUT_DIR / "mean_iou_barplot.png"
OUTPUT_CM_PLOT = OUTPUT_DIR / "confusion_matrix.png"


# ── MASK DIRECTORIES ──────────────────────────────────────────
GT_FREE_DIR = GT_ROOT / "occupancy" / "free_space_mask"
PRED_FREE_DIR = PRED_ROOT / "occupancy" / "free_space_mask"

GT_STRICT_DIR = GT_ROOT / "occupancy" / "strict_corridor_mask"
PRED_STRICT_DIR = PRED_ROOT / "occupancy" / "strict_corridor_mask"

GT_DYN_DIR = GT_ROOT / "occupancy" / "dynamic_obstacle_mask"
PRED_DYN_DIR = PRED_ROOT / "occupancy" / "dynamic_obstacle_mask"


def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_summary_csv(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Summary CSV not found: {path}")

    rows = {}
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_id = row["frame_id"]
            rows[frame_id] = row
    return rows


def parse_float(value):
    if value is None:
        return None
    s = str(value).strip()
    if s == "" or s.lower() == "none":
        return None
    try:
        v = float(s)
        if math.isinf(v) or math.isnan(v):
            return v
        return v
    except ValueError:
        return None


def parse_label(value):
    if value is None:
        return None
    return str(value).strip().upper()


def safe_mae_pair(gt_val, pred_val):
    if gt_val is None or pred_val is None:
        return None
    if not np.isfinite(gt_val) or not np.isfinite(pred_val):
        return None
    return abs(gt_val - pred_val)


def load_binary_mask(path: Path):
    if not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = img[:, :, 0]
    return img > 0


def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray):
    if mask_a is None or mask_b is None:
        return None
    if mask_a.shape != mask_b.shape:
        return None

    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()

    if union == 0:
        return 1.0

    return inter / union


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def mean_or_none(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return float(np.mean(vals))


def format_float(val, ndigits=4):
    if val is None:
        return "N/A"
    return f"{val:.{ndigits}f}"


def save_mean_iou_barplot(avg_free_iou, avg_strict_iou, avg_dyn_iou, output_path: Path):
    labels = [
        "Free-space",
        "Strict corridor",
        "Dynamic obstacle",
    ]
    values = [
        avg_free_iou if avg_free_iou is not None else 0.0,
        avg_strict_iou if avg_strict_iou is not None else 0.0,
        avg_dyn_iou if avg_dyn_iou is not None else 0.0,
    ]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values)

    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Mean IoU")
    ax.set_title(f"Phase 2 Mean IoU Metrics ({SPLIT})")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.02,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(tp, fp, fn, tn, output_path: Path):
    cm = np.array([
        [tn, fp],
        [fn, tp],
    ], dtype=int)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm)

    ax.set_title(f"Confusion Matrix ({SPLIT})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("GT")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["SAFE", "UNSAFE"])
    ax.set_yticklabels(["SAFE", "UNSAFE"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ensure_output_dir()

    gt_rows = read_summary_csv(GT_SUMMARY_CSV)
    pred_rows = read_summary_csv(PRED_SUMMARY_CSV)

    common_frames = sorted(set(gt_rows.keys()) & set(pred_rows.keys()))
    if len(common_frames) == 0:
        raise RuntimeError("No common frame IDs found between GT and PRED summaries.")

    total = 0
    correct = 0

    # UNSAFE is positive
    tp = fp = fn = tn = 0

    width_maes = []
    dist_maes = []

    free_ious = []
    strict_ious = []
    dyn_ious = []

    framewise_rows = []

    for frame_id in common_frames:
        gt = gt_rows[frame_id]
        pred = pred_rows[frame_id]

        gt_decision = parse_label(gt.get("safe_status"))
        pred_decision = parse_label(pred.get("safe_status"))

        gt_width = parse_float(gt.get("available_width_m"))
        pred_width = parse_float(pred.get("available_width_m"))

        gt_dist = parse_float(gt.get("nearest_dynamic_obstacle_m"))
        pred_dist = parse_float(pred.get("nearest_dynamic_obstacle_m"))

        if gt_decision is not None and pred_decision is not None:
            total += 1
            if gt_decision == pred_decision:
                correct += 1

            gt_pos = (gt_decision == "UNSAFE")
            pred_pos = (pred_decision == "UNSAFE")

            if gt_pos and pred_pos:
                tp += 1
            elif (not gt_pos) and pred_pos:
                fp += 1
            elif gt_pos and (not pred_pos):
                fn += 1
            else:
                tn += 1

        width_mae = safe_mae_pair(gt_width, pred_width)
        dist_mae = safe_mae_pair(gt_dist, pred_dist)

        if width_mae is not None:
            width_maes.append(width_mae)
        if dist_mae is not None:
            dist_maes.append(dist_mae)

        gt_free = load_binary_mask(GT_FREE_DIR / f"{frame_id}.png")
        pred_free = load_binary_mask(PRED_FREE_DIR / f"{frame_id}.png")

        gt_strict = load_binary_mask(GT_STRICT_DIR / f"{frame_id}.png")
        pred_strict = load_binary_mask(PRED_STRICT_DIR / f"{frame_id}.png")

        gt_dyn = load_binary_mask(GT_DYN_DIR / f"{frame_id}.png")
        pred_dyn = load_binary_mask(PRED_DYN_DIR / f"{frame_id}.png")

        free_iou = compute_iou(gt_free, pred_free)
        strict_iou = compute_iou(gt_strict, pred_strict)
        dyn_iou = compute_iou(gt_dyn, pred_dyn)

        if free_iou is not None:
            free_ious.append(free_iou)
        if strict_iou is not None:
            strict_ious.append(strict_iou)
        if dyn_iou is not None:
            dyn_ious.append(dyn_iou)

        framewise_rows.append({
            "frame_id": frame_id,
            "gt_decision": gt_decision,
            "pred_decision": pred_decision,
            "decision_match": int(gt_decision == pred_decision) if gt_decision and pred_decision else "",
            "gt_available_width_m": gt_width,
            "pred_available_width_m": pred_width,
            "available_width_mae": width_mae,
            "gt_nearest_obstacle_m": gt_dist,
            "pred_nearest_obstacle_m": pred_dist,
            "nearest_obstacle_mae": dist_mae,
            "free_space_iou": free_iou,
            "strict_corridor_iou": strict_iou,
            "dynamic_obstacle_iou": dyn_iou,
        })

    decision_accuracy = correct / total if total > 0 else None
    unsafe_precision, unsafe_recall, unsafe_f1 = precision_recall_f1(tp, fp, fn)

    avg_width_mae = mean_or_none(width_maes)
    avg_dist_mae = mean_or_none(dist_maes)

    avg_free_iou = mean_or_none(free_ious)
    avg_strict_iou = mean_or_none(strict_ious)
    avg_dyn_iou = mean_or_none(dyn_ious)

    with open(OUTPUT_CSV, "w", newline="") as f:
        fieldnames = [
            "frame_id",
            "gt_decision",
            "pred_decision",
            "decision_match",
            "gt_available_width_m",
            "pred_available_width_m",
            "available_width_mae",
            "gt_nearest_obstacle_m",
            "pred_nearest_obstacle_m",
            "nearest_obstacle_mae",
            "free_space_iou",
            "strict_corridor_iou",
            "dynamic_obstacle_iou",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in framewise_rows:
            writer.writerow(row)

    save_mean_iou_barplot(
        avg_free_iou,
        avg_strict_iou,
        avg_dyn_iou,
        OUTPUT_IOU_PLOT,
    )

    save_confusion_matrix_plot(tp, fp, fn, tn, OUTPUT_CM_PLOT)

    report_lines = [
        "============================================================",
        "Phase 2 GT vs Pred Metrics Report",
        "============================================================",
        f"Split: {SPLIT}",
        f"GT root:   {GT_ROOT}",
        f"Pred root: {PRED_ROOT}",
        f"Common frames: {len(common_frames)}",
        "",
        "Decision metrics",
        "----------------",
        f"Decision accuracy              : {format_float(decision_accuracy)}",
        f"UNSAFE precision               : {format_float(unsafe_precision)}",
        f"UNSAFE recall                  : {format_float(unsafe_recall)}",
        f"UNSAFE F1                      : {format_float(unsafe_f1)}",
        "",
        "Confusion matrix (UNSAFE as positive)",
        "-------------------------------------",
        f"TP: {tp}",
        f"FP: {fp}",
        f"FN: {fn}",
        f"TN: {tn}",
        "",
        "Mean mask IoU metrics",
        "---------------------",
        f"Mean free-space mask IoU       : {format_float(avg_free_iou)}",
        f"Mean strict corridor mask IoU  : {format_float(avg_strict_iou)}",
        f"Mean dynamic obstacle mask IoU : {format_float(avg_dyn_iou)}",
        "",
        "Scalar error metrics",
        "--------------------",
        f"Available-width MAE (m)        : {format_float(avg_width_mae)}",
        f"Nearest-obstacle MAE (m)       : {format_float(avg_dist_mae)}",
        "",
        f"Framewise CSV     : {OUTPUT_CSV}",
        f"Report file       : {OUTPUT_TXT}",
        f"Mean IoU bar plot : {OUTPUT_IOU_PLOT}",
        f"Confusion matrix  : {OUTPUT_CM_PLOT}",
        "============================================================",
    ]

    with open(OUTPUT_TXT, "w") as f:
        f.write("\n".join(report_lines))

    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
