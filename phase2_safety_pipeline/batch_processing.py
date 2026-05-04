#!/usr/bin/env python3
# =============================================================
# FILE: phase2_batch_test_2.py
#
# PURPOSE:
#   Batch Phase 2 processing for the Vision-CBF project.
#   Processes every frame in a chosen dataset split and saves:
#     - traversable mask
#     - dynamic obstacle mask
#     - static non-traversable mask
#     - widened rectangular ROI mask
#     - free-space mask
#     - strict corridor visualization mask
#     - occupancy-style map
#     - safety overlay
#     - 3x2 panel visualization
#     - CSV summary row per frame
#
# USAGE:
#   python3 phase2_batch_test.py
#
# NOTE:
#   This is the batch version of your current working
#   phase2_demo_1.py logic, with switchable semantic input:
#     - GT semantic labels from carla_dataset/<split>/semantic/
#     - predicted semantic labels from semantic_pred/<split>/
#
# IMPORTANT LABEL CONVENTION:
#   This script assumes semantic labels are already stored in the
#   same project/raw ID space for both GT and predictions:
#
#     0  -> unlabeled / ignored
#     1  -> building
#     3  -> wall/fence/barrier
#     5  -> pole/sign/light
#     6  -> road
#     7  -> sidewalk
#     8  -> vegetation/terrain
#     9  -> vehicle
#     10 -> sky
#
#   Pedestrian/rider are not expected as a separate class here,
#   because the current dataset/prediction pipeline maps them to 0.
# =============================================================

from pathlib import Path
import csv
import cv2
import numpy as np
import math


# ── PATH CONFIG ───────────────────────────────────────────────
HOME_DIR = Path.home()
PROJECT_ROOT = HOME_DIR / "Desktop" / "Vision_CBF"

DATASET_ROOT = PROJECT_ROOT / "carla_dataset_test_final"
PRED_ROOT = PROJECT_ROOT / "semantic_pred"
PHASE2_ROOT = PROJECT_ROOT / "phase2"

# Choose split to process
SPLIT = "test"          # e.g. 'test', 'val', 'train'

# Semantic input mode
SEMANTIC_MODE = "pred"    # "gt" or "pred"

if SEMANTIC_MODE == "gt":
    SEMANTIC_SOURCE = "carla_gt"
elif SEMANTIC_MODE == "pred":
    SEMANTIC_SOURCE = "model_pred"
else:
    raise ValueError("SEMANTIC_MODE must be 'gt' or 'pred'")

# If True, vegetation/terrain counts as static non-traversable
USE_CONSERVATIVE_VEGETATION = False

# Camera parameters from collector
IMG_W = 640
IMG_H = 480
FOV_DEG = 90.0

# Forward ROI for turning scenarios
ROI_X_MIN_FRAC = 0.15
ROI_X_MAX_FRAC = 0.85
ROI_Y_MIN_FRAC = 0.45
ROI_Y_MAX_FRAC = 0.95

# Distance and width parameters
LOOKAHEAD_DISTANCE_M = 15.0
IMMEDIATE_DISTANCE_M = 3.0

VEHICLE_WIDTH_M = 1.8
MIN_SAFE_WIDTH_M = 2.3
IMMEDIATE_EXTRA_MARGIN = 0.3

# Depth preview configuration
DEPTH_PREVIEW_MAX_METERS = 80.0

# Visualization colors (BGR)
COLOR_TRAVERSABLE = (0, 255, 0)       # green
COLOR_DYNAMIC_OBS = (0, 0, 255)       # red
COLOR_STATIC_NONTRAV = (0, 165, 255)  # orange
COLOR_IGNORE = (0, 0, 0)              # black
COLOR_OTHER = (80, 80, 80)            # dark gray
COLOR_ROI = (0, 255, 255)             # yellow
COLOR_NEAREST_PT = (255, 255, 0)      # cyan
COLOR_WIDTH_ROW = (255, 0, 255)       # magenta
COLOR_STRICT_CORRIDOR = (0, 255, 0)   # green boundary

# Overlay opacity parameters
STRICT_CORRIDOR_ALPHA = 0.25


# ── LABEL DEFINITIONS (ALIGNED TO CURRENT COLLECTOR/PREDICTIONS) ────────────
LABELS = {
    0: "background",
    1: "building",
    3: "wall_fence_barrier",
    5: "pole_sign_light",
    6: "road",
    7: "sidewalk",
    8: "vegetation_terrain",
    9: "vehicle",
    10: "sky",
}

TRAVERSABLE_IDS = {6}
STATIC_NONTRAVERSABLE_IDS = {1, 3, 5, 7}
OPTIONAL_STATIC_IDS = {8}
DYNAMIC_OBSTACLE_IDS = {9}
IGNORE_IDS = {0, 10}


# ── OUTPUT DIRECTORIES ────────────────────────────────────────
SPLIT_PHASE2_ROOT = PHASE2_ROOT / SPLIT / SEMANTIC_SOURCE

TRAVERSABLE_DIR = SPLIT_PHASE2_ROOT / "occupancy" / "traversable_mask"
DYNAMIC_OBS_DIR = SPLIT_PHASE2_ROOT / "occupancy" / "dynamic_obstacle_mask"
STATIC_NONTRAV_DIR = SPLIT_PHASE2_ROOT / "occupancy" / "static_nontraversable_mask"
ROI_DIR = SPLIT_PHASE2_ROOT / "occupancy" / "roi_mask"
FREE_SPACE_DIR = SPLIT_PHASE2_ROOT / "occupancy" / "free_space_mask"
STRICT_CORRIDOR_DIR = SPLIT_PHASE2_ROOT / "occupancy" / "strict_corridor_mask"
OCCUPANCY_DIR = SPLIT_PHASE2_ROOT / "occupancy" / "occupancy_map"

OVERLAY_DIR = SPLIT_PHASE2_ROOT / "safety" / "overlays"
PANEL_DIR = SPLIT_PHASE2_ROOT / "safety" / "panels"
METRICS_DIR = SPLIT_PHASE2_ROOT / "safety" / "metrics"

SUMMARY_CSV = METRICS_DIR / "summary.csv"


def ensure_dirs():
    dirs = [
        TRAVERSABLE_DIR,
        DYNAMIC_OBS_DIR,
        STATIC_NONTRAV_DIR,
        ROI_DIR,
        FREE_SPACE_DIR,
        STRICT_CORRIDOR_DIR,
        OCCUPANCY_DIR,
        OVERLAY_DIR,
        PANEL_DIR,
        METRICS_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def get_frame_ids(split: str):
    rgb_dir = DATASET_ROOT / split / "rgb"
    if not rgb_dir.exists():
        raise FileNotFoundError(f"RGB directory not found: {rgb_dir}")

    frame_ids = sorted([p.stem for p in rgb_dir.glob("*.png")])
    return frame_ids


def remap_prediction_to_project_ids(pred_semantic: np.ndarray) -> np.ndarray:
    """
    Predictions are already saved in the same project/raw ID space
    as the GT semantic folder, so no additional remapping is needed.
    """
    return pred_semantic.copy()


def load_inputs(split: str, frame_id: str):
    rgb_path = DATASET_ROOT / split / "rgb" / f"{frame_id}.png"
    depth_path = DATASET_ROOT / split / "depth" / f"{frame_id}.npy"

    if SEMANTIC_MODE == "gt":
        semantic_path = DATASET_ROOT / split / "semantic" / f"{frame_id}.png"
    elif SEMANTIC_MODE == "pred":
        semantic_path = PRED_ROOT / split / f"{frame_id}.png"
    else:
        raise ValueError("SEMANTIC_MODE must be 'gt' or 'pred'")

    if not rgb_path.exists():
        raise FileNotFoundError(f"RGB file not found: {rgb_path}")
    if not depth_path.exists():
        raise FileNotFoundError(f"Depth file not found: {depth_path}")
    if not semantic_path.exists():
        raise FileNotFoundError(f"Semantic file not found: {semantic_path}")

    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = np.load(str(depth_path)).astype(np.float32)
    semantic = cv2.imread(str(semantic_path), cv2.IMREAD_UNCHANGED)

    if semantic is None:
        raise ValueError(f"Could not read semantic label image: {semantic_path}")

    if semantic.ndim == 3:
        semantic = semantic[:, :, 0]

    if SEMANTIC_MODE == "pred":
        semantic = remap_prediction_to_project_ids(semantic)

    if rgb.shape[:2] != depth.shape[:2] or rgb.shape[:2] != semantic.shape[:2]:
        raise ValueError(
            "RGB, depth, and semantic shapes do not match: "
            f"rgb={rgb.shape}, depth={depth.shape}, semantic={semantic.shape}"
        )

    return rgb, depth, semantic


def build_traversable_mask(semantic: np.ndarray) -> np.ndarray:
    return np.isin(semantic, list(TRAVERSABLE_IDS)).astype(np.uint8) * 255


def build_dynamic_obstacle_mask(semantic: np.ndarray) -> np.ndarray:
    return np.isin(semantic, list(DYNAMIC_OBSTACLE_IDS)).astype(np.uint8) * 255


def build_static_nontraversable_mask(semantic: np.ndarray) -> np.ndarray:
    static_ids = set(STATIC_NONTRAVERSABLE_IDS)
    if USE_CONSERVATIVE_VEGETATION:
        static_ids |= OPTIONAL_STATIC_IDS
    return np.isin(semantic, list(static_ids)).astype(np.uint8) * 255


def build_roi_mask(height: int, width: int) -> np.ndarray:
    roi = np.zeros((height, width), dtype=np.uint8)

    x_min = int(ROI_X_MIN_FRAC * width)
    x_max = int(ROI_X_MAX_FRAC * width)
    y_min = int(ROI_Y_MIN_FRAC * height)
    y_max = int(ROI_Y_MAX_FRAC * height)

    roi[y_min:y_max, x_min:x_max] = 255
    return roi


def build_free_space_mask(traversable_mask: np.ndarray,
                          dynamic_obstacle_mask: np.ndarray,
                          roi_mask: np.ndarray) -> np.ndarray:
    free_space = ((traversable_mask > 0) & (roi_mask > 0) & ~(dynamic_obstacle_mask > 0)).astype(np.uint8) * 255
    return free_space


def build_occupancy_map(traversable_mask: np.ndarray,
                        dynamic_obstacle_mask: np.ndarray,
                        static_nontraversable_mask: np.ndarray,
                        semantic: np.ndarray) -> np.ndarray:
    occ = np.zeros((semantic.shape[0], semantic.shape[1], 3), dtype=np.uint8)

    ignore = np.isin(semantic, list(IGNORE_IDS))
    traversable = traversable_mask > 0
    dynamic_obstacle = dynamic_obstacle_mask > 0
    static_nontrav = static_nontraversable_mask > 0

    other = ~(ignore | traversable | dynamic_obstacle | static_nontrav)

    occ[ignore] = COLOR_IGNORE
    occ[traversable] = COLOR_TRAVERSABLE
    occ[dynamic_obstacle] = COLOR_DYNAMIC_OBS
    occ[static_nontrav] = COLOR_STATIC_NONTRAV
    occ[other] = COLOR_OTHER

    return occ


def get_fx_pixels(img_w: int, fov_deg: float) -> float:
    return img_w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))


def get_contiguous_segment_containing_x(binary_row: np.ndarray, x_center: int):
    if x_center < 0 or x_center >= binary_row.shape[0]:
        return None
    if binary_row[x_center] == 0:
        return None

    left = x_center
    while left - 1 >= 0 and binary_row[left - 1] > 0:
        left -= 1

    right = x_center
    while right + 1 < binary_row.shape[0] and binary_row[right + 1] > 0:
        right += 1

    return left, right


def estimate_segment_width_m(left: int, right: int, depth_m: float, fx_pixels: float) -> float:
    pixel_width = max(0, right - left + 1)
    return (pixel_width * depth_m) / fx_pixels


def draw_mask_boundary(base_img: np.ndarray, mask: np.ndarray, color, thickness=2):
    out = base_img.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, thickness)
    return out


def build_strict_corridor_mask(free_space_mask: np.ndarray,
                               roi_mask: np.ndarray,
                               lookahead_distance_m: float,
                               depth: np.ndarray) -> np.ndarray:
    h, w = free_space_mask.shape
    strict_corridor = np.zeros((h, w), dtype=np.uint8)
    x_center = w // 2

    roi_rows = np.where(np.any(roi_mask > 0, axis=1))[0]

    for y in roi_rows:
        roi_row = roi_mask[y] > 0
        valid_depth_row = roi_row & np.isfinite(depth[y]) & (depth[y] > 0.0)
        if not np.any(valid_depth_row):
            continue

        row_depth_median = float(np.median(depth[y][valid_depth_row]))
        if row_depth_median > lookahead_distance_m:
            continue

        free_row = ((free_space_mask[y] > 0) & roi_row).astype(np.uint8)
        segment = get_contiguous_segment_containing_x(free_row, x_center)

        if segment is not None:
            left, right = segment
            strict_corridor[y, left:right + 1] = 255

    return strict_corridor


def find_nearest_obstacle_component(depth: np.ndarray,
                                    dynamic_obstacle_mask: np.ndarray,
                                    roi_mask: np.ndarray):
    dyn_in_roi = ((dynamic_obstacle_mask > 0) & (roi_mask > 0)).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dyn_in_roi, connectivity=8)

    best_label = None
    best_distance = np.inf
    best_point = None

    valid_depth = np.isfinite(depth) & (depth > 0.0)

    for label_id in range(1, num_labels):
        comp_mask = labels == label_id
        comp_valid = comp_mask & valid_depth
        if not np.any(comp_valid):
            continue

        comp_depths = depth[comp_valid]
        comp_nearest = float(np.min(comp_depths))

        if comp_nearest < best_distance:
            best_distance = comp_nearest
            coords = np.argwhere(comp_valid)
            nearest_idx = int(np.argmin(comp_depths))
            yx = coords[nearest_idx]
            best_point = (int(yx[1]), int(yx[0]))  # (x, y)
            best_label = label_id

    if best_label is None:
        return {
            "exists": False,
            "nearest_obstacle_m": np.inf,
            "nearest_point": None,
            "component_mask": None,
            "component_rows": [],
            "num_dynamic_obstacle_pixels_in_roi": 0,
        }

    component_mask = labels == best_label
    component_rows = np.where(np.any(component_mask, axis=1))[0].tolist()

    return {
        "exists": True,
        "nearest_obstacle_m": best_distance,
        "nearest_point": best_point,
        "component_mask": component_mask,
        "component_rows": component_rows,
        "num_dynamic_obstacle_pixels_in_roi": int(np.count_nonzero(dyn_in_roi)),
    }


def measure_min_local_width(depth: np.ndarray,
                            free_space_mask: np.ndarray,
                            roi_mask: np.ndarray,
                            obstacle_info: dict,
                            fx_pixels: float):
    if not obstacle_info["exists"]:
        return {
            "available_width_m": None,
            "required_width_m": None,
            "decision_row_y": None,
            "decision_row_segment": None,
            "row_measurements": [],
        }

    x_center = depth.shape[1] // 2
    component_rows = obstacle_info["component_rows"]

    row_measurements = []

    for y in component_rows:
        roi_row = roi_mask[y] > 0
        if not np.any(roi_row):
            continue

        valid_depth_row = roi_row & np.isfinite(depth[y]) & (depth[y] > 0.0)
        if not np.any(valid_depth_row):
            continue

        row_depth_median = float(np.median(depth[y][valid_depth_row]))

        if row_depth_median > LOOKAHEAD_DISTANCE_M:
            continue

        free_row = ((free_space_mask[y] > 0) & roi_row).astype(np.uint8)
        segment = get_contiguous_segment_containing_x(free_row, x_center)

        if segment is None:
            width_m = 0.0
            row_measurements.append({
                "y": int(y),
                "row_depth_median": row_depth_median,
                "left": None,
                "right": None,
                "width_m": float(width_m),
            })
        else:
            left, right = segment
            width_m = estimate_segment_width_m(left, right, row_depth_median, fx_pixels)
            row_measurements.append({
                "y": int(y),
                "row_depth_median": row_depth_median,
                "left": int(left),
                "right": int(right),
                "width_m": float(width_m),
            })

    if len(row_measurements) == 0:
        available_width_m = 0.0
        if obstacle_info["nearest_point"] is not None:
            decision_row_y = obstacle_info["nearest_point"][1]
        else:
            decision_row_y = None
        decision_row_segment = None
    else:
        worst = min(row_measurements, key=lambda r: r["width_m"])
        available_width_m = float(worst["width_m"])
        decision_row_y = worst["y"]
        if worst["left"] is not None and worst["right"] is not None:
            decision_row_segment = (worst["left"], worst["right"])
        else:
            decision_row_segment = None

    d_near = obstacle_info["nearest_obstacle_m"]
    if d_near <= IMMEDIATE_DISTANCE_M:
        required_width_m = MIN_SAFE_WIDTH_M + IMMEDIATE_EXTRA_MARGIN
    elif d_near <= LOOKAHEAD_DISTANCE_M:
        required_width_m = MIN_SAFE_WIDTH_M
    else:
        required_width_m = None

    return {
        "available_width_m": available_width_m,
        "required_width_m": required_width_m,
        "decision_row_y": decision_row_y,
        "decision_row_segment": decision_row_segment,
        "row_measurements": row_measurements,
    }


def compute_safety(depth: np.ndarray,
                   dynamic_obstacle_mask: np.ndarray,
                   free_space_mask: np.ndarray,
                   roi_mask: np.ndarray):
    fx_pixels = get_fx_pixels(IMG_W, FOV_DEG)

    obstacle_info = find_nearest_obstacle_component(depth, dynamic_obstacle_mask, roi_mask)

    width_info = measure_min_local_width(
        depth=depth,
        free_space_mask=free_space_mask,
        roi_mask=roi_mask,
        obstacle_info=obstacle_info,
        fx_pixels=fx_pixels,
    )

    if not obstacle_info["exists"]:
        safe_status = "SAFE"
    else:
        w_available = width_info["available_width_m"]
        required_width = width_info["required_width_m"]

        if required_width is None:
            safe_status = "SAFE"
        elif w_available >= required_width:
            safe_status = "SAFE"
        else:
            safe_status = "UNSAFE"

    return {
        "nearest_obstacle_m": obstacle_info["nearest_obstacle_m"],
        "nearest_point": obstacle_info["nearest_point"],
        "num_dynamic_obstacle_pixels_in_roi": obstacle_info["num_dynamic_obstacle_pixels_in_roi"],
        "available_width_m": width_info["available_width_m"],
        "required_width_m": width_info["required_width_m"],
        "decision_row_y": width_info["decision_row_y"],
        "decision_row_segment": width_info["decision_row_segment"],
        "safe_status": safe_status,
    }


def colorize_semantic(semantic: np.ndarray) -> np.ndarray:
    color = np.zeros((semantic.shape[0], semantic.shape[1], 3), dtype=np.uint8)
    palette = {
        0: (0, 0, 0),
        1: (70, 70, 70),
        3: (102, 102, 156),
        5: (153, 153, 153),
        6: (255, 0, 0),
        7: (0, 255, 255),
        8: (35, 142, 107),
        9: (0, 0, 255),
        10: (180, 130, 70),
    }
    for cls_id, bgr in palette.items():
        color[semantic == cls_id] = bgr
    return color


def depth_to_preview(depth_m: np.ndarray, max_m: float = DEPTH_PREVIEW_MAX_METERS) -> np.ndarray:
    clipped = np.clip(depth_m, 0.0, max_m)
    norm = (clipped / max_m * 255.0).astype(np.uint8)
    inv = 255 - norm
    return cv2.applyColorMap(inv, cv2.COLORMAP_TURBO)


def gray_to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


def make_overlay(rgb: np.ndarray,
                 dynamic_obstacle_mask: np.ndarray,
                 static_nontraversable_mask: np.ndarray,
                 roi_mask: np.ndarray,
                 strict_corridor_mask: np.ndarray,
                 safety_result: dict) -> np.ndarray:
    overlay = rgb.copy()

    static_pixels = static_nontraversable_mask > 0
    overlay[static_pixels] = (
        0.70 * overlay[static_pixels] + 0.30 * np.array(COLOR_STATIC_NONTRAV)
    ).astype(np.uint8)

    dynamic_pixels = dynamic_obstacle_mask > 0
    overlay[dynamic_pixels] = (
        0.65 * overlay[dynamic_pixels] + 0.35 * np.array(COLOR_DYNAMIC_OBS)
    ).astype(np.uint8)

    h, w = roi_mask.shape
    x_min = int(ROI_X_MIN_FRAC * w)
    x_max = int(ROI_X_MAX_FRAC * w)
    y_min = int(ROI_Y_MIN_FRAC * h)
    y_max = int(ROI_Y_MAX_FRAC * h)
    cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), COLOR_ROI, 2)

    strict_pixels = strict_corridor_mask > 0
    overlay[strict_pixels] = (
        (1.0 - STRICT_CORRIDOR_ALPHA) * overlay[strict_pixels]
        + STRICT_CORRIDOR_ALPHA * np.array(COLOR_STRICT_CORRIDOR)
    ).astype(np.uint8)

    overlay = draw_mask_boundary(
        overlay,
        strict_corridor_mask,
        COLOR_STRICT_CORRIDOR,
        thickness=2
    )

    nearest_point = safety_result["nearest_point"]
    if nearest_point is not None:
        cv2.circle(overlay, nearest_point, 5, COLOR_NEAREST_PT, -1)

    decision_row_y = safety_result["decision_row_y"]
    decision_row_segment = safety_result["decision_row_segment"]
    if decision_row_y is not None:
        y = int(decision_row_y)
        if decision_row_segment is not None:
            left, right = decision_row_segment
            cv2.line(overlay, (left, y), (right, y), COLOR_WIDTH_ROW, 3)
        else:
            cx = w // 2
            s = 10
            cv2.line(overlay, (cx - s, y - s), (cx + s, y + s), COLOR_WIDTH_ROW, 3)
            cv2.line(overlay, (cx - s, y + s), (cx + s, y - s), COLOR_WIDTH_ROW, 3)

    nearest = safety_result["nearest_obstacle_m"]
    nearest_text = "inf" if np.isinf(nearest) else f"{nearest:.2f} m"

    width_text = "N/A"
    if safety_result["available_width_m"] is not None:
        width_text = f"{safety_result['available_width_m']:.2f} m"

    req_text = "N/A"
    if safety_result["required_width_m"] is not None:
        req_text = f"{safety_result['required_width_m']:.2f} m"

    status = safety_result["safe_status"]

    cv2.putText(
        overlay,
        f"Nearest dynamic obstacle in ROI: {nearest_text}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        f"Available width: {width_text} | Required width: {req_text}",
        (15, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        f"Decision: {status}",
        (15, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if status == "SAFE" else (0, 0, 255),
        2,
        cv2.LINE_AA,
    )

    return overlay


def add_title(img: np.ndarray, title: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 35), (0, 0, 0), -1)
    cv2.putText(
        out,
        title,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def make_panel(rgb: np.ndarray,
               semantic_color: np.ndarray,
               depth: np.ndarray,
               free_space_mask: np.ndarray,
               occupancy_map: np.ndarray,
               overlay: np.ndarray) -> np.ndarray:
    depth_preview = depth_to_preview(depth)
    free_space_bgr = gray_to_bgr(free_space_mask)

    rgb_t = add_title(rgb, "RGB Image")
    depth_t = add_title(depth_preview, "Depth Map")
    sem_t = add_title(semantic_color, "Semantic Segmentation")

    occ_t = add_title(occupancy_map, "Occupancy map")
    free_t = add_title(free_space_bgr, "Free-space mask")
    ov_t = add_title(overlay, "Safety overlay")

    top = np.hstack([rgb_t, depth_t, sem_t])
    bottom = np.hstack([occ_t, free_t, ov_t])
    panel = np.vstack([top, bottom])
    return panel


def write_summary_header():
    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_id",
            "split",
            "semantic_source",
            "semantic_mode",
            "nearest_dynamic_obstacle_m",
            "available_width_m",
            "required_width_m",
            "safe_status",
            "num_dynamic_obstacle_pixels_in_roi",
            "lookahead_distance_m",
            "immediate_distance_m",
            "min_safe_width_m",
            "immediate_extra_margin",
            "use_conservative_vegetation",
        ])


def append_summary(frame_id: str, safety_result: dict):
    with open(SUMMARY_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            frame_id,
            SPLIT,
            SEMANTIC_SOURCE,
            SEMANTIC_MODE,
            safety_result["nearest_obstacle_m"],
            safety_result["available_width_m"],
            safety_result["required_width_m"],
            safety_result["safe_status"],
            safety_result["num_dynamic_obstacle_pixels_in_roi"],
            LOOKAHEAD_DISTANCE_M,
            IMMEDIATE_DISTANCE_M,
            MIN_SAFE_WIDTH_M,
            IMMEDIATE_EXTRA_MARGIN,
            USE_CONSERVATIVE_VEGETATION,
        ])


def process_frame(frame_id: str):
    rgb, depth, semantic = load_inputs(SPLIT, frame_id)

    traversable_mask = build_traversable_mask(semantic)
    dynamic_obstacle_mask = build_dynamic_obstacle_mask(semantic)
    static_nontraversable_mask = build_static_nontraversable_mask(semantic)
    roi_mask = build_roi_mask(semantic.shape[0], semantic.shape[1])
    free_space_mask = build_free_space_mask(traversable_mask, dynamic_obstacle_mask, roi_mask)
    strict_corridor_mask = build_strict_corridor_mask(
        free_space_mask=free_space_mask,
        roi_mask=roi_mask,
        lookahead_distance_m=LOOKAHEAD_DISTANCE_M,
        depth=depth
    )

    occupancy_map = build_occupancy_map(
        traversable_mask,
        dynamic_obstacle_mask,
        static_nontraversable_mask,
        semantic
    )

    safety_result = compute_safety(depth, dynamic_obstacle_mask, free_space_mask, roi_mask)

    semantic_color = colorize_semantic(semantic)
    overlay = make_overlay(
        rgb,
        dynamic_obstacle_mask,
        static_nontraversable_mask,
        roi_mask,
        strict_corridor_mask,
        safety_result
    )
    panel = make_panel(
        rgb,
        semantic_color,
        depth,
        free_space_mask,
        occupancy_map,
        overlay
    )

    cv2.imwrite(str(TRAVERSABLE_DIR / f"{frame_id}.png"), traversable_mask)
    cv2.imwrite(str(DYNAMIC_OBS_DIR / f"{frame_id}.png"), dynamic_obstacle_mask)
    cv2.imwrite(str(STATIC_NONTRAV_DIR / f"{frame_id}.png"), static_nontraversable_mask)
    cv2.imwrite(str(ROI_DIR / f"{frame_id}.png"), roi_mask)
    cv2.imwrite(str(FREE_SPACE_DIR / f"{frame_id}.png"), free_space_mask)
    cv2.imwrite(str(STRICT_CORRIDOR_DIR / f"{frame_id}.png"), strict_corridor_mask)
    cv2.imwrite(str(OCCUPANCY_DIR / f"{frame_id}.png"), occupancy_map)

    cv2.imwrite(str(OVERLAY_DIR / f"{frame_id}.png"), overlay)
    cv2.imwrite(str(PANEL_DIR / f"{frame_id}.png"), panel)

    append_summary(frame_id, safety_result)

    return safety_result


def main():
    ensure_dirs()

    frame_ids = get_frame_ids(SPLIT)
    if len(frame_ids) == 0:
        print(f"No frames found in split '{SPLIT}'.")
        return

    write_summary_header()

    print("=" * 72)
    print("Phase 2 batch test")
    print("=" * 72)
    print(f"SPLIT                     = {SPLIT}")
    print(f"NUM_FRAMES                = {len(frame_ids)}")
    print(f"SEMANTIC_MODE             = {SEMANTIC_MODE}")
    print(f"SEMANTIC_SOURCE           = {SEMANTIC_SOURCE}")
    print(f"OUTPUT_ROOT               = {SPLIT_PHASE2_ROOT}")
    print(f"LOOKAHEAD_DISTANCE_M      = {LOOKAHEAD_DISTANCE_M}")
    print(f"IMMEDIATE_DISTANCE_M      = {IMMEDIATE_DISTANCE_M}")
    print(f"MIN_SAFE_WIDTH_M          = {MIN_SAFE_WIDTH_M}")
    print(f"IMMEDIATE_EXTRA_MARGIN    = {IMMEDIATE_EXTRA_MARGIN}")
    print(f"CONSERVATIVE_VEG          = {USE_CONSERVATIVE_VEGETATION}")
    print("=" * 72)

    safe_count = 0
    unsafe_count = 0
    failed_frames = []

    for i, frame_id in enumerate(frame_ids, start=1):
        try:
            result = process_frame(frame_id)
            status = result["safe_status"]
            if status == "SAFE":
                safe_count += 1
            else:
                unsafe_count += 1

            nearest = result["nearest_obstacle_m"]
            nearest_text = "inf" if np.isinf(nearest) else f"{nearest:.2f} m"

            print(
                f"[{i:04d}/{len(frame_ids):04d}] "
                f"{frame_id} | {status:6s} | "
                f"nearest={nearest_text} | "
                f"avail={result['available_width_m']}"
            )

        except Exception as e:
            failed_frames.append((frame_id, str(e)))
            print(f"[{i:04d}/{len(frame_ids):04d}] {frame_id} | FAILED | {e}")

    print("\n" + "=" * 72)
    print("BATCH COMPLETE")
    print("=" * 72)
    print(f"SAFE frames   : {safe_count}")
    print(f"UNSAFE frames : {unsafe_count}")
    print(f"FAILED frames : {len(failed_frames)}")
    print(f"Summary CSV   : {SUMMARY_CSV}")

    if failed_frames:
        print("\nFailed frame details:")
        for frame_id, err in failed_frames:
            print(f"  {frame_id}: {err}")


if __name__ == "__main__":
    main()
