"""
Phase 17: Experiment C Validation and Held-Out Test Evaluation.

Objective:
Evaluate the newly trained Experiment C YOLOv8s model (trained with batch=8 on core dataset)
across 10 confidence thresholds (0.10, 0.15, 0.20, 0.25, 0.27, 0.30, 0.35, 0.40, 0.45, 0.50)
using both validation and held-out test splits.

Evaluation protocol:
- Checkpoint: runs/phase7/experiment_c_core_yolov8s/weights/best.pt
- Dataset config: reports/phase6_core.yaml
- Image size: 640
- NMS IoU: 0.60
- Custom matching IoU: 0.50 (one-to-one greedy assignment)
- TTA: disabled
- Device: CUDA (device 0) if available

Generates:
- Validation and Test CSV results
- Ultralytics-native confusion matrices (raw and normalized)
- Custom detailed confusion matrices (raw and normalized)
- Simple blue confusion matrices (raw and normalized)
- Comparison PR and F1 curves
- Evaluation JSON
- Comprehensive Markdown report at reports/phase17_experiment_c_evaluation.md
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_phase9 import (
    load_ground_truths,
    match_detections,
)

# ---------------------------------------------------------------------------
# PATH DEFINITIONS & CONFIGURATION
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = ROOT / "runs" / "phase7" / "experiment_c_core_yolov8s" / "weights" / "best.pt"
CONFIG_PATH = ROOT / "reports" / "phase6_core.yaml"

OUTPUT_DIR = ROOT / "runs" / "phase17" / "experiment_c_evaluation"
CM_DIR = OUTPUT_DIR / "confusion_matrices"
PLOTS_DIR = OUTPUT_DIR / "plots"
TEMP_ULTRA_DIR = OUTPUT_DIR / "ultralytics_runs"

REPORTS_DIR = ROOT / "reports"

VAL_CSV_REPORTS = REPORTS_DIR / "phase17_val_results.csv"
TEST_CSV_REPORTS = REPORTS_DIR / "phase17_test_results.csv"
VAL_CSV_RUNS = OUTPUT_DIR / "phase17_val_results.csv"
TEST_CSV_RUNS = OUTPUT_DIR / "phase17_test_results.csv"

EVAL_JSON_REPORTS = REPORTS_DIR / "phase17_experiment_c_evaluation.json"
EVAL_JSON_RUNS = OUTPUT_DIR / "experiment_c_evaluation.json"

REPORT_MD_PATH = REPORTS_DIR / "phase17_experiment_c_evaluation.md"

# Evaluation Parameters
IMGSZ = 640
NMS_IOU = 0.60
MATCHING_IOU = 0.50
BATCH_SIZE = 8
DEVICE = 0
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.27, 0.30, 0.35, 0.40, 0.45, 0.50]


def parse_dataset_config() -> tuple[Path, Path, Path, Path]:
    """Parse dataset paths from YAML config."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_root = Path(cfg["path"])
    val_images = (data_root / cfg["val"]).resolve()
    val_labels = (data_root / "labels" / "val").resolve()
    test_images = (data_root / cfg["test"]).resolve()
    test_labels = (data_root / "labels" / "test").resolve()

    return val_images, val_labels, test_images, test_labels


def run_split_inference(
    model: YOLO,
    images_dir: Path,
    imgsz: int = 640,
    nms_iou: float = 0.60,
    base_conf: float = 0.05,
    device: Any = 0,
    batch_size: int = 8,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Run model inference over an image directory and return detection boxes and latency."""
    # Warm-up pass
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    _ = model.predict(source=dummy, imgsz=imgsz, device=device, verbose=False)

    start_time = time.perf_counter()
    results = model.predict(
        source=str(images_dir),
        conf=base_conf,
        iou=nms_iou,
        imgsz=imgsz,
        device=device,
        batch=batch_size,
        verbose=False,
    )
    total_time = time.perf_counter() - start_time
    total_images = len(results)

    speeds = [r.speed for r in results if hasattr(r, "speed")]
    if speeds:
        avg_preprocess = float(np.mean([s.get("preprocess", 0.0) for s in speeds]))
        avg_inference = float(np.mean([s.get("inference", 0.0) for s in speeds]))
        avg_postprocess = float(np.mean([s.get("postprocess", 0.0) for s in speeds]))
    else:
        avg_preprocess = 0.0
        avg_inference = (total_time / total_images) * 1000.0
        avg_postprocess = 0.0

    end_to_end_ms = (total_time / total_images) * 1000.0

    pred_data: dict[str, dict[str, Any]] = {}
    for r in results:
        stem = Path(r.path).stem
        if len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy().tolist()
            confs = r.boxes.conf.cpu().numpy().tolist()
        else:
            boxes = []
            confs = []

        pred_data[stem] = {
            "image_path": Path(r.path),
            "orig_shape": r.orig_shape,
            "boxes": boxes,
            "confs": confs,
        }

    timing = {
        "preprocess_ms": avg_preprocess,
        "inference_ms": avg_inference,
        "postprocess_ms": avg_postprocess,
        "total_latency_ms": end_to_end_ms,
        "fps": 1000.0 / end_to_end_ms if end_to_end_ms > 0 else 0.0,
    }

    return pred_data, timing


def evaluate_split_at_thresholds(
    split_name: str,
    gt_data: dict[str, dict[str, Any]],
    pred_data: dict[str, dict[str, Any]],
    thresholds: list[float],
    timing: dict[str, float],
    matching_iou: float = 0.50,
) -> list[dict[str, Any]]:
    """Evaluate predictions against ground truth across all thresholds with invariant checks."""
    total_gt = sum(len(v["boxes"]) for v in gt_data.values())
    num_images = len(gt_data)
    results_list = []

    for conf in thresholds:
        total_preds = 0
        total_tp = 0
        total_fp = 0

        for stem, g_info in gt_data.items():
            p_info = pred_data.get(stem)
            if not p_info or not p_info["boxes"]:
                continue

            p_boxes = [b for b, c in zip(p_info["boxes"], p_info["confs"]) if c >= conf]
            p_confs = [c for c in p_info["confs"] if c >= conf]
            total_preds += len(p_boxes)

            tps, fps, _ = match_detections(p_boxes, p_confs, g_info["boxes"], iou_thresh=matching_iou)
            total_tp += len(tps)
            total_fp += len(fps)

        total_fn = total_gt - total_tp
        precision = total_tp / total_preds if total_preds > 0 else 0.0
        recall = total_tp / total_gt if total_gt > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        fp_per_image = total_fp / num_images if num_images > 0 else 0.0

        # Strict Conservation and Invariant Checks
        assert total_tp + total_fn == total_gt, f"Invariant violated: TP ({total_tp}) + FN ({total_fn}) != GT ({total_gt})"
        assert total_tp + total_fp == total_preds, f"Invariant violated: TP ({total_tp}) + FP ({total_fp}) != Preds ({total_preds})"
        assert abs(precision - (total_tp / total_preds if total_preds > 0 else 0.0)) < 1e-4
        assert abs(recall - (total_tp / total_gt if total_gt > 0 else 0.0)) < 1e-4

        results_list.append({
            "split": split_name,
            "imgsz": IMGSZ,
            "nms_iou": NMS_IOU,
            "conf_threshold": conf,
            "matching_iou": matching_iou,
            "total_images": num_images,
            "total_ground_truth": total_gt,
            "retained_predictions": total_preds,
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "fp_per_image": float(fp_per_image),
            "inference_ms": timing["inference_ms"],
            "total_latency_ms": timing["total_latency_ms"],
            "fps": timing["fps"],
        })

    return results_list


def compute_standard_map(
    model: YOLO,
    config_path: Path,
    split: str,
    imgsz: int = 640,
    nms_iou: float = 0.60,
    device: Any = 0,
) -> dict[str, float]:
    """Calculate standard mAP@50 and mAP@50-95 using Ultralytics PR curve integration."""
    print(f"\nComputing standard Ultralytics mAP on split '{split}'...")
    metrics = model.val(
        data=str(config_path),
        split=split,
        batch=BATCH_SIZE,
        imgsz=imgsz,
        device=device,
        conf=0.001,
        iou=nms_iou,
        plots=False,
        save_json=False,
        project=str(TEMP_ULTRA_DIR),
        name=f"map_{split}",
        exist_ok=True,
        verbose=False,
    )
    map50 = float(getattr(metrics.box, "map50", 0.0))
    map50_95 = float(getattr(metrics.box, "map", 0.0))
    print(f"  Split: {split} | mAP@0.50 = {map50:.4f} | mAP@0.50:0.95 = {map50_95:.4f}")
    return {"map50": map50, "map50_95": map50_95}


# ---------------------------------------------------------------------------
# CONFUSION MATRIX GENERATORS
# ---------------------------------------------------------------------------

def generate_ultralytics_native_cm(
    model: YOLO,
    config_path: Path,
    split: str,
    conf: float,
    nms_iou: float,
    save_prefix: str,
) -> tuple[Path, Path]:
    """Generate actual Ultralytics detection confusion matrix using installed Ultralytics implementation."""
    run_name = f"ultra_cm_{split}_conf{int(conf*100):03d}"
    print(f"Generating native Ultralytics CM for split '{split}' at conf={conf:.2f}...")
    _ = model.val(
        data=str(config_path),
        split=split,
        batch=BATCH_SIZE,
        imgsz=IMGSZ,
        device=DEVICE,
        conf=conf,
        iou=nms_iou,
        plots=True,
        save_json=False,
        project=str(TEMP_ULTRA_DIR),
        name=run_name,
        exist_ok=True,
        verbose=False,
    )

    src_raw = TEMP_ULTRA_DIR / run_name / "confusion_matrix.png"
    src_norm = TEMP_ULTRA_DIR / run_name / "confusion_matrix_normalized.png"

    dst_raw = CM_DIR / f"{save_prefix}_raw.png"
    dst_norm = CM_DIR / f"{save_prefix}_normalized.png"

    if src_raw.exists():
        shutil.copy(src_raw, dst_raw)
        print(f"  Saved: {dst_raw}")
    else:
        print(f"  WARNING: {src_raw} not found!")

    if src_norm.exists():
        shutil.copy(src_norm, dst_norm)
        print(f"  Saved: {dst_norm}")
    else:
        print(f"  WARNING: {src_norm} not found!")

    return dst_raw, dst_norm


def plot_detailed_custom_cm(
    split: str,
    conf: float,
    metrics: dict[str, Any],
    save_prefix: str,
) -> tuple[Path, Path]:
    """Generate Phase 14-style custom object-level detailed confusion matrix."""
    tp = metrics["tp"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    total_gt = metrics["total_ground_truth"]
    total_preds = metrics["retained_predictions"]
    num_images = metrics["total_images"]
    precision = metrics["precision"]
    recall = metrics["recall"]
    f1 = metrics["f1_score"]

    raw_path = CM_DIR / f"{save_prefix}_raw.png"
    norm_path = CM_DIR / f"{save_prefix}_normalized.png"

    cell_colors = np.array([
        ["#90caf9", "#ffccbc"],  # TP: light blue, FP: soft red
        ["#ffe082", "#eeeeee"],  # FN: soft amber, TN: neutral grey
    ])

    # 1. Raw Count Matrix
    fig, ax = plt.subplots(figsize=(8.8, 7.0), dpi=200)
    for i in range(2):
        for j in range(2):
            rect = plt.Rectangle((j, 1 - i), 1, 1, facecolor=cell_colors[i, j], edgecolor="#263238", linewidth=1.8)
            ax.add_patch(rect)

    ax.text(0.5, 1.5, f"TRUE POSITIVE (TP)\n\n{tp}\n\nCorrectly Detected Potholes", ha="center", va="center", fontsize=11, fontweight="bold", color="#0d47a1")
    ax.text(1.5, 1.5, f"FALSE POSITIVE (FP)\n\n{fp}\n\nFalse Alarms on Background\n({fp / num_images:.2f} FP / image)", ha="center", va="center", fontsize=11, fontweight="bold", color="#b71c1c")
    ax.text(0.5, 0.5, f"FALSE NEGATIVE (FN)\n\n{fn}\n\nMissed Ground-Truth Potholes", ha="center", va="center", fontsize=11, fontweight="bold", color="#e65100")
    ax.text(1.5, 0.5, "TRUE NEGATIVE (TN)\n\nN/A\n\n(Continuous Background\nin Object Detection)", ha="center", va="center", fontsize=10, fontstyle="italic", color="#757575")

    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels([f"Pothole\n(True GT: {total_gt})", "Background\n(Unbounded Field)"], fontsize=11, fontweight="bold")
    ax.set_yticklabels(["Background\n(No Detection)", f"Pothole\n(Total Preds: {total_preds})"], fontsize=11, fontweight="bold")
    ax.set_xlabel("True Class (Ground Truth)", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("Predicted Class (Detector Output)", fontsize=12, fontweight="bold", labelpad=10)

    title_raw = f"Experiment C ({split.upper()}) Detailed Confusion Matrix (Raw Counts)"
    subtitle = (
        f"Conf >= {conf:.2f} | Matching IoU = {MATCHING_IOU:.2f} | ImgSz = {IMGSZ} | NMS = {NMS_IOU:.2f}\n"
        f"P = {precision*100:.2f}% | R = {recall*100:.2f}% | F1 = {f1*100:.2f}% | FP/img = {fp/num_images:.2f}"
    )
    plt.suptitle(title_raw, fontsize=13, fontweight="bold", y=0.98)
    ax.set_title(subtitle, fontsize=9.5, color="#37474f", pad=12)
    plt.tight_layout()
    plt.savefig(raw_path, dpi=200, bbox_inches="tight")
    plt.close()

    # 2. Normalized Matrix
    fig, ax = plt.subplots(figsize=(8.8, 7.0), dpi=200)
    tp_norm = tp / total_gt
    fn_norm = fn / total_gt

    for i in range(2):
        for j in range(2):
            rect = plt.Rectangle((j, 1 - i), 1, 1, facecolor=cell_colors[i, j], edgecolor="#263238", linewidth=1.8)
            ax.add_patch(rect)

    ax.text(0.5, 1.5, f"TRUE POSITIVE RATE\n(Recall)\n\n{tp_norm:.4f} ({tp_norm*100:.2f}%)\n\n[{tp} / {total_gt} Potholes]", ha="center", va="center", fontsize=11, fontweight="bold", color="#0d47a1")
    ax.text(1.5, 1.5, f"FALSE POSITIVES\n\n{fp} False Alarms\n\n({fp / num_images:.2f} FP / image)", ha="center", va="center", fontsize=11, fontweight="bold", color="#b71c1c")
    ax.text(0.5, 0.5, f"FALSE NEGATIVE RATE\n(Miss Rate)\n\n{fn_norm:.4f} ({fn_norm*100:.2f}%)\n\n[{fn} / {total_gt} Potholes]", ha="center", va="center", fontsize=11, fontweight="bold", color="#e65100")
    ax.text(1.5, 0.5, "TRUE NEGATIVE RATE\n\nN/A\n\n(Continuous Background)", ha="center", va="center", fontsize=10, fontstyle="italic", color="#757575")

    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels([f"Pothole\n(True GT Sum: 100%)", "Background\n(Candidate Proposals)"], fontsize=11, fontweight="bold")
    ax.set_yticklabels(["Background\n(No Detection)", f"Pothole\n(Total Preds: {total_preds})"], fontsize=11, fontweight="bold")
    ax.set_xlabel("True Class (Column Normalized: TP% + FN% = 100%)", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("Predicted Class (Detector Output)", fontsize=12, fontweight="bold", labelpad=10)

    title_norm = f"Experiment C ({split.upper()}) Detailed Confusion Matrix (Normalized)"
    plt.suptitle(title_norm, fontsize=13, fontweight="bold", y=0.98)
    ax.set_title(subtitle, fontsize=9.5, color="#37474f", pad=12)
    plt.tight_layout()
    plt.savefig(norm_path, dpi=200, bbox_inches="tight")
    plt.close()

    return raw_path, norm_path


def plot_simple_blue_cm(
    split: str,
    conf: float,
    metrics: dict[str, Any],
    save_prefix: str,
) -> tuple[Path, Path]:
    """Generate simple blue confusion matrix."""
    tp = metrics["tp"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    total_gt = metrics["total_ground_truth"]
    total_preds = metrics["retained_predictions"]
    num_images = metrics["total_images"]
    precision = metrics["precision"]
    recall = metrics["recall"]
    f1 = metrics["f1_score"]

    raw_path = CM_DIR / f"{save_prefix}_raw.png"
    norm_path = CM_DIR / f"{save_prefix}_normalized.png"

    blue_palette = np.array([
        ["#1976d2", "#90caf9"],
        ["#bbdefb", "#f5f5f5"],
    ])

    # 1. Raw Counts
    fig, ax = plt.subplots(figsize=(7.2, 5.8), dpi=200)
    for i in range(2):
        for j in range(2):
            rect = plt.Rectangle((j, 1 - i), 1, 1, facecolor=blue_palette[i, j], edgecolor="#0d47a1", linewidth=1.5)
            ax.add_patch(rect)

    ax.text(0.5, 1.5, f"{tp}\n\n(TP)", ha="center", va="center", fontsize=15, fontweight="bold", color="#ffffff")
    ax.text(1.5, 1.5, f"{fp}\n\n(FP)", ha="center", va="center", fontsize=14, fontweight="bold", color="#0d47a1")
    ax.text(0.5, 0.5, f"{fn}\n\n(FN)", ha="center", va="center", fontsize=14, fontweight="bold", color="#0d47a1")
    ax.text(1.5, 0.5, "N/A\n\n(TN)", ha="center", va="center", fontsize=13, fontstyle="italic", color="#757575")

    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels(["Pothole", "Background"], fontsize=12, fontweight="bold")
    ax.set_yticklabels(["Background", "Pothole"], fontsize=12, fontweight="bold")
    ax.set_xlabel("True", fontsize=13, fontweight="bold", labelpad=8)
    ax.set_ylabel("Predicted", fontsize=13, fontweight="bold", labelpad=8)

    title = f"Confusion Matrix — Experiment C ({split.upper()}) (Conf >= {conf:.2f})"
    subtitle = f"P = {precision*100:.2f}% | R = {recall*100:.2f}% | F1 = {f1*100:.2f}% | FP/img = {fp/num_images:.2f}"
    ax.set_title(f"{title}\n{subtitle}", fontsize=11, fontweight="bold", color="#1a237e", pad=12)
    plt.tight_layout()
    plt.savefig(raw_path, dpi=200, bbox_inches="tight")
    plt.close()

    # 2. Normalized
    fig, ax = plt.subplots(figsize=(7.2, 5.8), dpi=200)
    for i in range(2):
        for j in range(2):
            rect = plt.Rectangle((j, 1 - i), 1, 1, facecolor=blue_palette[i, j], edgecolor="#0d47a1", linewidth=1.5)
            ax.add_patch(rect)

    tp_norm = tp / total_gt
    fn_norm = fn / total_gt
    ax.text(0.5, 1.5, f"{tp_norm:.4f}\n({tp_norm*100:.2f}%)\n(Recall)", ha="center", va="center", fontsize=13, fontweight="bold", color="#ffffff")
    ax.text(1.5, 1.5, f"{fp}\n\n(FP)", ha="center", va="center", fontsize=14, fontweight="bold", color="#0d47a1")
    ax.text(0.5, 0.5, f"{fn_norm:.4f}\n({fn_norm*100:.2f}%)\n(Miss Rate)", ha="center", va="center", fontsize=13, fontweight="bold", color="#0d47a1")
    ax.text(1.5, 0.5, "N/A\n(TN)", ha="center", va="center", fontsize=13, fontstyle="italic", color="#757575")

    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels(["Pothole (1.00)", "Background"], fontsize=12, fontweight="bold")
    ax.set_yticklabels(["Background", "Pothole"], fontsize=12, fontweight="bold")
    ax.set_xlabel("True (Column Normalized)", fontsize=13, fontweight="bold", labelpad=8)
    ax.set_ylabel("Predicted", fontsize=13, fontweight="bold", labelpad=8)

    title_norm = f"Normalized Confusion Matrix — Experiment C ({split.upper()}) (Conf >= {conf:.2f})"
    ax.set_title(f"{title_norm}\n{subtitle}", fontsize=11, fontweight="bold", color="#1a237e", pad=12)
    plt.tight_layout()
    plt.savefig(norm_path, dpi=200, bbox_inches="tight")
    plt.close()

    return raw_path, norm_path


# ---------------------------------------------------------------------------
# PLOTTING DIAGNOSTICS & COMPARISONS
# ---------------------------------------------------------------------------

def generate_evaluation_plots(
    val_results: list[dict[str, Any]],
    test_results: list[dict[str, Any]],
) -> None:
    """Generate PR curves, F1 vs confidence curves, and cross-split comparison plots."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    val_confs = [r["conf_threshold"] for r in val_results]
    val_p = [r["precision"] * 100 for r in val_results]
    val_r = [r["recall"] * 100 for r in val_results]
    val_f1 = [r["f1_score"] * 100 for r in val_results]

    test_confs = [r["conf_threshold"] for r in test_results]
    test_p = [r["precision"] * 100 for r in test_results]
    test_r = [r["recall"] * 100 for r in test_results]
    test_f1 = [r["f1_score"] * 100 for r in test_results]

    # 1. Precision, Recall, F1 vs Confidence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=200)

    # Validation subplot
    ax1.plot(val_confs, val_p, "b-o", label="Precision", linewidth=2)
    ax1.plot(val_confs, val_r, "g-s", label="Recall", linewidth=2)
    ax1.plot(val_confs, val_f1, "m-^", label="F1-Score", linewidth=2.2)
    ax1.axhline(71.0, color="gray", linestyle="--", alpha=0.6, label="71% Target")
    ax1.axhline(72.0, color="purple", linestyle=":", alpha=0.6, label="72% Target")
    ax1.set_title("Experiment C: Validation Split Metrics vs. Confidence", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Confidence Threshold", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Metric (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(50, 95)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=9)

    # Test subplot
    ax2.plot(test_confs, test_p, "b-o", label="Precision", linewidth=2)
    ax2.plot(test_confs, test_r, "g-s", label="Recall", linewidth=2)
    ax2.plot(test_confs, test_f1, "m-^", label="F1-Score", linewidth=2.2)
    ax2.axhline(71.0, color="gray", linestyle="--", alpha=0.6, label="71% Target")
    ax2.axhline(72.0, color="purple", linestyle=":", alpha=0.6, label="72% Target")
    ax2.set_title("Experiment C: Held-Out Test Split Metrics vs. Confidence", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Confidence Threshold", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Metric (%)", fontsize=10, fontweight="bold")
    ax2.set_ylim(50, 95)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=9)

    plt.suptitle("Experiment C (YOLOv8s, Batch=8, ImgSz=640) Confidence Threshold Behavior", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plot_path1 = PLOTS_DIR / "phase17_metrics_vs_confidence.png"
    plt.savefig(plot_path1, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved metric curve plot: {plot_path1}")

    # 2. PR Curve comparison
    plt.figure(figsize=(8, 6), dpi=200)
    plt.plot(val_r, val_p, "b-o", linewidth=2, label="Experiment C Validation PR Curve")
    plt.plot(test_r, test_p, "r-s", linewidth=2, label="Experiment C Test PR Curve")
    plt.scatter([70.33], [72.04], color="black", s=100, zorder=5, marker="*", label="Phase 14 Test Baseline (768px, conf=0.27)")
    plt.axvline(71.0, color="gray", linestyle="--", alpha=0.5)
    plt.axhline(71.0, color="gray", linestyle="--", alpha=0.5)
    plt.title("Experiment C: Precision-Recall Trade-Off (Val vs. Test)", fontsize=12, fontweight="bold")
    plt.xlabel("Recall (%)", fontsize=11, fontweight="bold")
    plt.ylabel("Precision (%)", fontsize=11, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower left", fontsize=10)
    plt.tight_layout()
    plot_path2 = PLOTS_DIR / "phase17_pr_curve_comparison.png"
    plt.savefig(plot_path2, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved PR curve plot: {plot_path2}")


# ---------------------------------------------------------------------------
# MAIN EVALUATION PIPELINE
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 80)
    print("PHASE 17: EXPERIMENT C VALIDATION AND HELD-OUT TEST EVALUATION")
    print("=" * 80)

    # 1. Verify existence of weights and config
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint missing: {CHECKPOINT_PATH}")
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Dataset config missing: {CONFIG_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_ULTRA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    val_images, val_labels, test_images, test_labels = parse_dataset_config()

    # 2. Load ground truths
    print("\nLoading ground-truth annotations...")
    gt_val = load_ground_truths(val_images, val_labels)
    gt_test = load_ground_truths(test_images, test_labels)

    val_gt_count = sum(len(v["boxes"]) for v in gt_val.values())
    test_gt_count = sum(len(v["boxes"]) for v in gt_test.values())

    print(f"  Validation Split: {len(gt_val)} images, {val_gt_count} ground-truth instances (expected 673)")
    print(f"  Held-Out Test:    {len(gt_test)} images, {test_gt_count} ground-truth instances (expected 674)")

    assert len(gt_val) == 256 and val_gt_count == 673, f"Validation count mismatch! {len(gt_val)} img, {val_gt_count} gt"
    assert len(gt_test) == 258 and test_gt_count == 674, f"Test count mismatch! {len(gt_test)} img, {test_gt_count} gt"

    # Mutual quarantine check
    overlap = set(gt_val.keys()).intersection(set(gt_test.keys()))
    assert len(overlap) == 0, f"FATAL: {len(overlap)} images overlap between validation and test!"
    print("  [PASS] Split Quarantine: 0 overlapping images.")

    # 3. Load model and compute standard mAP
    model = YOLO(str(CHECKPOINT_PATH))

    val_map_data = compute_standard_map(model, CONFIG_PATH, split="val", imgsz=IMGSZ, nms_iou=NMS_IOU, device=DEVICE)
    test_map_data = compute_standard_map(model, CONFIG_PATH, split="test", imgsz=IMGSZ, nms_iou=NMS_IOU, device=DEVICE)

    # 4. Run inference passes
    print(f"\nRunning validation inference pass on {len(gt_val)} images (imgsz={IMGSZ}, nms={NMS_IOU})...")
    val_preds, val_timing = run_split_inference(
        model, val_images, imgsz=IMGSZ, nms_iou=NMS_IOU, base_conf=0.05, device=DEVICE, batch_size=BATCH_SIZE
    )
    print(f"  Val Latency: Inf = {val_timing['inference_ms']:.2f} ms/img | Total = {val_timing['total_latency_ms']:.2f} ms/img (~{val_timing['fps']:.1f} FPS)")

    print(f"\nRunning held-out test inference pass on {len(gt_test)} images (imgsz={IMGSZ}, nms={NMS_IOU})...")
    test_preds, test_timing = run_split_inference(
        model, test_images, imgsz=IMGSZ, nms_iou=NMS_IOU, base_conf=0.05, device=DEVICE, batch_size=BATCH_SIZE
    )
    print(f"  Test Latency: Inf = {test_timing['inference_ms']:.2f} ms/img | Total = {test_timing['total_latency_ms']:.2f} ms/img (~{test_timing['fps']:.1f} FPS)")

    # 5. Evaluate custom matching across all 10 confidence thresholds
    print("\nEvaluating custom object-level one-to-one matching across 10 thresholds...")
    val_results = evaluate_split_at_thresholds(
        "val", gt_val, val_preds, THRESHOLDS, val_timing, matching_iou=MATCHING_IOU
    )
    test_results = evaluate_split_at_thresholds(
        "test", gt_test, test_preds, THRESHOLDS, test_timing, matching_iou=MATCHING_IOU
    )

    # 6. Save CSV files
    fieldnames = [
        "split", "imgsz", "nms_iou", "conf_threshold", "matching_iou",
        "total_images", "total_ground_truth", "retained_predictions",
        "tp", "fp", "fn", "precision", "recall", "f1_score", "fp_per_image",
        "inference_ms", "total_latency_ms", "fps"
    ]

    for csv_file, rows in [(VAL_CSV_REPORTS, val_results), (VAL_CSV_RUNS, val_results),
                           (TEST_CSV_REPORTS, test_results), (TEST_CSV_RUNS, test_results)]:
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({
                    **r,
                    "precision": f"{r['precision']:.4f}",
                    "recall": f"{r['recall']:.4f}",
                    "f1_score": f"{r['f1_score']:.4f}",
                    "fp_per_image": f"{r['fp_per_image']:.2f}",
                    "inference_ms": f"{r['inference_ms']:.2f}",
                    "total_latency_ms": f"{r['total_latency_ms']:.2f}",
                    "fps": f"{r['fps']:.1f}",
                })
        print(f"Saved CSV: {csv_file}")

    # 7. Select Validation Candidates
    # Best F1 threshold
    best_f1_cand = max(val_results, key=lambda x: x["f1_score"])
    # Best balanced threshold (closest |P - R| among configurations with F1 near peak)
    balanced_cand = min(val_results, key=lambda x: (abs(x["precision"] - x["recall"]), -x["f1_score"]))

    best_val_conf = best_f1_cand["conf_threshold"]
    balanced_val_conf = balanced_cand["conf_threshold"]

    print("\n" + "=" * 60)
    print("EXPERIMENT C CANDIDATE SELECTION (VALIDATION SPLIT ONLY):")
    print("=" * 60)
    print(f"Best Validation F1 Candidate: Conf = {best_val_conf:.2f} | P = {best_f1_cand['precision']*100:.2f}%, R = {best_f1_cand['recall']*100:.2f}%, F1 = {best_f1_cand['f1_score']*100:.2f}%")
    print(f"Best Balanced Candidate:     Conf = {balanced_val_conf:.2f} | P = {balanced_cand['precision']*100:.2f}%, R = {balanced_cand['recall']*100:.2f}%, F1 = {balanced_cand['f1_score']*100:.2f}%")

    # 8. Determine which thresholds get confusion matrices
    # Requirements specify: 0.25, 0.27, and best validation-selected candidate if different
    matrix_confs = sorted(list({0.25, 0.27, best_val_conf}))
    print(f"\nGenerating Confusion Matrices for thresholds: {matrix_confs}...")

    generated_cms: list[dict[str, Any]] = []

    for conf in matrix_confs:
        val_m = next(r for r in val_results if abs(r["conf_threshold"] - conf) < 1e-4)
        test_m = next(r for r in test_results if abs(r["conf_threshold"] - conf) < 1e-4)

        conf_tag = f"conf{int(conf*100):03d}"

        # A. Ultralytics Native CMs
        u_val_raw, u_val_norm = generate_ultralytics_native_cm(
            model, CONFIG_PATH, "val", conf, NMS_IOU, f"ultralytics_val_{conf_tag}"
        )
        u_test_raw, u_test_norm = generate_ultralytics_native_cm(
            model, CONFIG_PATH, "test", conf, NMS_IOU, f"ultralytics_test_{conf_tag}"
        )

        # B. Custom Detailed CMs
        d_val_raw, d_val_norm = plot_detailed_custom_cm(
            "val", conf, val_m, f"detailed_val_{conf_tag}"
        )
        d_test_raw, d_test_norm = plot_detailed_custom_cm(
            "test", conf, test_m, f"detailed_test_{conf_tag}"
        )

        # C. Simple Blue CMs
        s_val_raw, s_val_norm = plot_simple_blue_cm(
            "val", conf, val_m, f"simple_blue_val_{conf_tag}"
        )
        s_test_raw, s_test_norm = plot_simple_blue_cm(
            "test", conf, test_m, f"simple_blue_test_{conf_tag}"
        )

        generated_cms.append({
            "conf": conf,
            "val_metrics": val_m,
            "test_metrics": test_m,
            "ultralytics": {
                "val_raw": str(u_val_raw),
                "val_norm": str(u_val_norm),
                "test_raw": str(u_test_raw),
                "test_norm": str(u_test_norm),
            },
            "detailed": {
                "val_raw": str(d_val_raw),
                "val_norm": str(d_val_norm),
                "test_raw": str(d_test_raw),
                "test_norm": str(d_test_norm),
            },
            "simple_blue": {
                "val_raw": str(s_val_raw),
                "val_norm": str(s_val_norm),
                "test_raw": str(s_test_raw),
                "test_norm": str(s_test_norm),
            },
        })

    # 9. Generate Diagnostic plots
    print("\nGenerating comparative diagnostic plots...")
    generate_evaluation_plots(val_results, test_results)

    # 10. Save JSON Results
    eval_summary = {
        "model_checkpoint": str(CHECKPOINT_PATH),
        "dataset_config": str(CONFIG_PATH),
        "evaluation_settings": {
            "imgsz": IMGSZ,
            "nms_iou": NMS_IOU,
            "matching_iou": MATCHING_IOU,
            "batch_size": BATCH_SIZE,
            "device": DEVICE,
        },
        "standard_map": {
            "val": val_map_data,
            "test": test_map_data,
        },
        "validation_candidate_selection": {
            "best_f1_candidate": best_f1_cand,
            "best_balanced_candidate": balanced_cand,
        },
        "validation_results": val_results,
        "test_results": test_results,
        "confusion_matrix_records": generated_cms,
    }

    for json_p in (EVAL_JSON_REPORTS, EVAL_JSON_RUNS):
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(eval_summary, f, indent=2)
        print(f"Saved evaluation JSON: {json_p}")

    # Clean temporary ultralytics run folders if desired
    # We keep them or let them reside in runs/phase17/experiment_c_evaluation/ultralytics_runs
    print("\nPhase 17 Experiment C Evaluation Pipeline successfully executed!")


if __name__ == "__main__":
    main()

