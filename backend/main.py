import io
import json
import os
import uuid
import mimetypes
import sqlite3

from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

from backend.database import database_connection, initialize_database
from backend.backup_service import BackupError, create_deletion_backup


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "runs"
    / "phase7"
    / "experiment_c_core_yolov8s"
    / "weights"
    / "best.pt"
)

IMAGE_SIZE = 640
DEFAULT_CONFIDENCE = 0.25


def resolve_inference_device() -> int | str:
    """Resolve the inference device from INFERENCE_DEVICE or CUDA availability."""
    requested = os.getenv("INFERENCE_DEVICE", "auto").strip().lower()
    cuda_ready = torch.cuda.is_available() and torch.cuda.device_count() > 0

    if requested in {"", "auto"}:
        return 0 if cuda_ready else "cpu"

    if requested == "cpu":
        return "cpu"

    if requested in {"cuda", "gpu"}:
        if cuda_ready:
            return 0
        print(
            "Warning: INFERENCE_DEVICE requested CUDA, but CUDA is unavailable. "
            "Falling back to CPU."
        )
        return "cpu"

    index_str = requested.removeprefix("cuda:")
    if index_str.isdigit():
        idx = int(index_str)
        if cuda_ready and idx < torch.cuda.device_count():
            return idx
        print(
            f"Warning: Requested CUDA device '{requested}' is unavailable. "
            "Falling back to CPU."
        )
        return "cpu"

    print(
        f"Warning: Unrecognized INFERENCE_DEVICE='{requested}'. "
        "Using automatic device detection."
    )
    return 0 if cuda_ready else "cpu"


def format_inference_device(device: int | str) -> str:
    """Return a human-readable description of the selected inference device."""
    if isinstance(device, int):
        try:
            return f"cuda:{device} ({torch.cuda.get_device_name(device)})"
        except Exception:
            return f"cuda:{device}"
    return "cpu"

BACKEND_DIR = Path(__file__).resolve().parent
OBSERVATIONS_DIR = BACKEND_DIR / "uploads" / "observations"

ALLOWED_CONTENT_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
}

BOX_GREEN = "#22C55E"
MARKER_GREEN = "#15803D"
WHITE = "#FFFFFF"


# --------------------------------------------------
# Reports request models
# --------------------------------------------------

class SaveReportRequest(BaseModel):
    observation_id: int


# --------------------------------------------------
# Image helpers
# --------------------------------------------------

def get_annotated_filename(original_filename: str) -> str:
    """Derive an annotated filename from a stored original filename."""
    original_path = Path(original_filename)
    return f"{original_path.stem}_annotated{original_path.suffix}"


def get_safe_observation_path(relative_path: str) -> Path:
    """Resolve an image path while restricting it to the observations folder."""
    image_path = (PROJECT_ROOT / relative_path).resolve()
    allowed_directory = OBSERVATIONS_DIR.resolve()

    try:
        image_path.relative_to(allowed_directory)
    except ValueError:
        raise HTTPException(
            status_code=404,
            detail="Observation image not found.",
        )

    return image_path


def load_annotation_font(size: int):
    """Load a bold font on Windows, with a Pillow fallback."""
    candidates = [
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ]

    for font_path in candidates:
        if font_path.is_file():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                pass

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def create_annotated_image_from_detections(
    original_path: Path,
    annotated_path: Path,
    detections: list,
):
    """
    Create mobile-style annotations from saved detection coordinates:
    green boxes, numbered dark-green circles, and adjacent confidence badges.
    """

    with Image.open(original_path) as source_image:
        transposed_image = ImageOps.exif_transpose(source_image)
        base_image = transposed_image.convert("RGBA")

    image_width, image_height = base_image.size
    scale = max(1.0, min(image_height / 245.0, 8.0))

    box_width = max(2, round(2 * scale))
    circle_size = max(25, round(25 * scale))
    circle_border = max(2, round(2 * scale))
    badge_border = max(1, round(scale))
    badge_pad_x = max(6, round(6 * scale))
    badge_pad_y = max(2, round(2 * scale))
    badge_radius = max(4, round(4 * scale))
    marker_gap = max(2, round(3 * scale))

    number_font = load_annotation_font(max(11, round(11 * scale)))
    confidence_font = load_annotation_font(max(10, round(10 * scale)))

    overlay = Image.new("RGBA", base_image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    marker_number = 0

    for detection in detections:
        if not isinstance(detection, dict):
            continue

        box = detection.get("bounding_box")
        if not isinstance(box, dict):
            continue

        try:
            x1 = float(box["x1"])
            y1 = float(box["y1"])
            x2 = float(box["x2"])
            y2 = float(box["y2"])
            confidence = float(detection.get("confidence", 0))
        except (KeyError, TypeError, ValueError):
            continue

        values = (x1, y1, x2, y2, confidence)
        if not all(
            value == value and abs(value) != float("inf")
            for value in values
        ):
            continue

        x1 = max(0, min(x1, image_width - 1))
        y1 = max(0, min(y1, image_height - 1))
        x2 = max(0, min(x2, image_width - 1))
        y2 = max(0, min(y2, image_height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        marker_number += 1

        draw.rectangle(
            (x1, y1, x2, y2),
            fill=(34, 197, 94, 20),
            outline=BOX_GREEN,
            width=box_width,
        )

        number_text = str(marker_number)
        confidence_text = (
            f"{max(0.0, min(confidence, 1.0)) * 100:.1f}%"
        )

        number_bbox = draw.textbbox(
            (0, 0), number_text, font=number_font
        )
        number_w = number_bbox[2] - number_bbox[0]
        number_h = number_bbox[3] - number_bbox[1]

        confidence_bbox = draw.textbbox(
            (0, 0), confidence_text, font=confidence_font
        )
        confidence_w = confidence_bbox[2] - confidence_bbox[0]
        confidence_h = confidence_bbox[3] - confidence_bbox[1]

        badge_w = confidence_w + badge_pad_x * 2
        badge_h = confidence_h + badge_pad_y * 2
        group_w = circle_size + marker_gap + badge_w
        group_h = max(circle_size, badge_h)

        marker_x = max(
            0,
            min(x1, image_width - group_w),
        )
        marker_y = max(
            0,
            min(y1 - group_h / 2, image_height - group_h),
        )

        circle_left = marker_x
        circle_top = marker_y + (group_h - circle_size) / 2
        circle_right = circle_left + circle_size
        circle_bottom = circle_top + circle_size

        draw.ellipse(
            (circle_left, circle_top, circle_right, circle_bottom),
            fill=MARKER_GREEN,
            outline=WHITE,
            width=circle_border,
        )

        number_x = (
            circle_left
            + (circle_size - number_w) / 2
            - number_bbox[0]
        )
        number_y = (
            circle_top
            + (circle_size - number_h) / 2
            - number_bbox[1]
        )

        draw.text(
            (number_x, number_y),
            number_text,
            font=number_font,
            fill=WHITE,
        )

        badge_left = circle_right + marker_gap
        badge_top = marker_y + (group_h - badge_h) / 2
        badge_right = badge_left + badge_w
        badge_bottom = badge_top + badge_h

        draw.rounded_rectangle(
            (badge_left, badge_top, badge_right, badge_bottom),
            radius=badge_radius,
            fill=MARKER_GREEN,
            outline=WHITE,
            width=badge_border,
        )

        draw.text(
            (
                badge_left + badge_pad_x - confidence_bbox[0],
                badge_top + badge_pad_y - confidence_bbox[1],
            ),
            confidence_text,
            font=confidence_font,
            fill=WHITE,
        )

    result_image = Image.alpha_composite(
        base_image, overlay
    ).convert("RGB")

    annotated_path.parent.mkdir(parents=True, exist_ok=True)
    result_image.save(annotated_path)


# --------------------------------------------------
# Observation deletion helpers
# --------------------------------------------------

def delete_observation_image_files(rows):
    """
    Delete the original and annotated images belonging to observations.

    Only files inside OBSERVATIONS_DIR are eligible for deletion.
    Unrelated files and directories are never removed.
    """

    deleted_files = 0
    cleanup_warnings = []

    allowed_directory = OBSERVATIONS_DIR.resolve()

    for row in rows:
        try:
            original_path = get_safe_observation_path(
                row["image_path"]
            )

            annotated_relative_path = (
                Path(row["image_path"]).parent
                / get_annotated_filename(row["image_filename"])
            )

            annotated_path = get_safe_observation_path(
                str(annotated_relative_path)
            )

            image_paths = {
                original_path,
                annotated_path,
            }

            for image_path in image_paths:
                resolved_path = image_path.resolve()
                resolved_path.relative_to(allowed_directory)

                if resolved_path.is_file():
                    resolved_path.unlink()
                    deleted_files += 1

        except Exception as exc:
            warning = (
                f"Observation #{row['id']}: "
                f"{type(exc).__name__}: {exc}"
            )

            cleanup_warnings.append(warning)
            print(f"Image cleanup warning: {warning}")

    return deleted_files, cleanup_warnings


def create_backup_or_cancel_deletion(
    operation: str,
    target_id,
    observation_records,
    report_records,
):
    """
    Create and verify a deletion backup.

    A BackupError is converted into an HTTP 500 response. Callers must invoke
    this helper before deleting any database record or image file.
    """

    try:
        backup_result = create_deletion_backup(
            operation=operation,
            target_id=target_id,
            observation_records=observation_records,
            report_records=report_records,
        )

        if not isinstance(backup_result, dict):
            raise BackupError(
                "The backup service returned an invalid result."
            )

        if not backup_result.get("success"):
            raise BackupError(
                "The backup service did not confirm a successful backup."
            )

        if not backup_result.get("database_verified"):
            raise BackupError(
                "The database snapshot was not verified."
            )

        if not backup_result.get("backup_id"):
            raise BackupError(
                "The backup service did not return a backup ID."
            )

        return backup_result

    except BackupError as exc:
        print(
            f"Deletion cancelled: verified backup failed: {exc}"
        )
        raise HTTPException(
            status_code=500,
            detail=(
                "Deletion was cancelled because a verified backup "
                "could not be created. No records or images were deleted."
            ),
        )

    except Exception as exc:
        print(
            "Deletion cancelled: unexpected backup error: "
            f"{type(exc).__name__}: {exc}"
        )
        raise HTTPException(
            status_code=500,
            detail=(
                "Deletion was cancelled because a verified backup "
                "could not be created. No records or images were deleted."
            ),
        )


# --------------------------------------------------
# Model lifecycle
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Loading YOLO model from: {MODEL_PATH}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"YOLO checkpoint not found: {MODEL_PATH}"
        )

    OBSERVATIONS_DIR.mkdir(parents=True, exist_ok=True)
    initialize_database()
    print("Observation database initialized.")

    selected_device = resolve_inference_device()
    app.state.device = selected_device
    print(f"Inference device selected: {format_inference_device(selected_device)}")

    app.state.model = YOLO(str(MODEL_PATH))
    print("YOLO model loaded successfully.")

    yield

    app.state.model = None
    app.state.device = None
    print("YOLO model released.")


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Pothole Detection API",
    description=(
        "Local API for the YOLOv8 pothole detection mobile application."
    ),
    version="1.8.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "message": "Pothole Detection API is running.",
        "status": "online",
    }


@app.get("/health")
def health_check():
    model = getattr(app.state, "model", None)

    return {
        "status": "healthy" if model is not None else "starting",
        "model_loaded": model is not None,
    }


# --------------------------------------------------
# Reports helpers
# --------------------------------------------------

REPORT_SELECT = """
    SELECT
        reports.id AS report_id,
        reports.observation_id,
        reports.saved_at,
        observations.image_filename,
        observations.source,
        observations.observed_at,
        observations.created_at,
        observations.latitude,
        observations.longitude,
        observations.gps_accuracy,
        observations.location_status,
        observations.image_width,
        observations.image_height,
        observations.confidence_threshold,
        observations.pothole_count,
        observations.average_confidence,
        observations.detections_json
    FROM reports
    INNER JOIN observations
        ON observations.id = reports.observation_id
"""


def serialize_report(row):
    """Convert a joined report and observation row into an API response."""

    try:
        detections = json.loads(row["detections_json"])
    except (TypeError, json.JSONDecodeError):
        detections = []

    if not isinstance(detections, list):
        detections = []

    return {
        "id": row["report_id"],
        "observation_id": row["observation_id"],
        "saved_at": row["saved_at"],
        "image_filename": row["image_filename"],
        "source": row["source"],
        "observed_at": row["observed_at"],
        "created_at": row["created_at"],
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "gps_accuracy": row["gps_accuracy"],
        "location_status": row["location_status"],
        "image_width": row["image_width"],
        "image_height": row["image_height"],
        "confidence_threshold": row["confidence_threshold"],
        "pothole_count": row["pothole_count"],
        "average_confidence": row["average_confidence"],
        "detections": detections,
    }


# --------------------------------------------------
# Save an observation to Reports
# --------------------------------------------------

@app.post("/reports", status_code=201)
def save_report(request: SaveReportRequest):
    observation_id = request.observation_id

    if observation_id < 1:
        raise HTTPException(
            status_code=400,
            detail="Observation ID must be a positive integer.",
        )

    try:
        with database_connection() as connection:
            observation = connection.execute(
                """
                SELECT id
                FROM observations
                WHERE id = ?
                """,
                (observation_id,),
            ).fetchone()

            if observation is None:
                raise HTTPException(
                    status_code=404,
                    detail="Observation not found.",
                )

            existing_report = connection.execute(
                """
                SELECT id
                FROM reports
                WHERE observation_id = ?
                """,
                (observation_id,),
            ).fetchone()

            if existing_report is not None:
                raise HTTPException(
                    status_code=409,
                    detail="This observation is already saved in Reports.",
                )

            saved_at = datetime.now(timezone.utc).isoformat()

            cursor = connection.execute(
                """
                INSERT INTO reports (
                    observation_id,
                    saved_at
                )
                VALUES (?, ?)
                """,
                (observation_id, saved_at),
            )

            report_id = cursor.lastrowid

            row = connection.execute(
                REPORT_SELECT + " WHERE reports.id = ?",
                (report_id,),
            ).fetchone()

        print(
            f"Report #{report_id} saved successfully "
            f"for observation #{observation_id}."
        )

        return {
            "success": True,
            "message": "Observation saved to Reports.",
            "report": serialize_report(row),
        }

    except HTTPException:
        raise

    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=409,
            detail="This observation is already saved in Reports.",
        )

    except Exception as exc:
        print(
            f"Failed to save report for observation #{observation_id}: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not save the report.",
        )


# --------------------------------------------------
# Retrieve saved reports
# --------------------------------------------------

@app.get("/reports")
def get_reports(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    try:
        with database_connection() as connection:
            total = connection.execute(
                "SELECT COUNT(*) FROM reports"
            ).fetchone()[0]

            rows = connection.execute(
                REPORT_SELECT
                + """
                ORDER BY reports.saved_at DESC, reports.id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()

        reports = [serialize_report(row) for row in rows]

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(reports) < total,
            "reports": reports,
        }

    except Exception as exc:
        print(
            f"Failed to retrieve reports: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve saved reports.",
        )


# --------------------------------------------------
# Reports summary
# --------------------------------------------------

@app.get("/reports/summary")
def get_reports_summary():
    try:
        with database_connection() as connection:
            total_reports = connection.execute(
                "SELECT COUNT(*) FROM reports"
            ).fetchone()[0]

            total_potholes = connection.execute(
                "SELECT COALESCE(SUM(pothole_count), 0) FROM observations"
            ).fetchone()[0]

            total_observations = connection.execute(
                "SELECT COUNT(*) FROM observations"
            ).fetchone()[0]

        return {
            "total_reports": total_reports,
            "total_potholes_detected": total_potholes,
            "total_observations": total_observations,
        }

    except Exception as exc:
        print(
            f"Failed to retrieve reports summary: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve the reports summary.",
        )


# --------------------------------------------------
# Retrieve one saved report
# --------------------------------------------------

@app.get("/reports/{report_id}")
def get_report(report_id: int):
    if report_id < 1:
        raise HTTPException(
            status_code=400,
            detail="Report ID must be a positive integer.",
        )

    try:
        with database_connection() as connection:
            row = connection.execute(
                REPORT_SELECT + " WHERE reports.id = ?",
                (report_id,),
            ).fetchone()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Report not found.",
            )

        return serialize_report(row)

    except HTTPException:
        raise

    except Exception as exc:
        print(
            f"Failed to retrieve report #{report_id}: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve the report.",
        )


# --------------------------------------------------
# Delete one saved report
# --------------------------------------------------

@app.delete("/reports/{report_id}")
def delete_report(report_id: int):
    """
    Back up a saved report and its linked observation context, then delete
    only the report row. The History observation and its images remain.
    """

    if report_id < 1:
        raise HTTPException(
            status_code=400,
            detail="Report ID must be a positive integer.",
        )

    try:
        with database_connection() as connection:
            report_row = connection.execute(
                """
                SELECT *
                FROM reports
                WHERE id = ?
                """,
                (report_id,),
            ).fetchone()

            if report_row is None:
                raise HTTPException(
                    status_code=404,
                    detail="Report not found.",
                )

            observation_row = connection.execute(
                """
                SELECT *
                FROM observations
                WHERE id = ?
                """,
                (report_row["observation_id"],),
            ).fetchone()

            report_record = dict(report_row)
            observation_records = (
                [dict(observation_row)]
                if observation_row is not None
                else []
            )

        # Backup is created and verified before the report is deleted.
        backup_result = create_backup_or_cancel_deletion(
            operation="report",
            target_id=report_id,
            observation_records=observation_records,
            report_records=[report_record],
        )

        with database_connection() as connection:
            # Recheck existence in case the record changed after backup.
            current_report = connection.execute(
                "SELECT id FROM reports WHERE id = ?",
                (report_id,),
            ).fetchone()

            if current_report is None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "The report changed before deletion. "
                        "The backup was retained, but no report was deleted."
                    ),
                )

            connection.execute(
                "DELETE FROM reports WHERE id = ?",
                (report_id,),
            )

        print(
            f"Report #{report_id} deleted after verified backup "
            f"{backup_result['backup_id']}."
        )

        return {
            "success": True,
            "message": f"Report #{report_id} deleted.",
            "deleted_reports": 1,
            "backup_id": backup_result["backup_id"],
            "backup_path": backup_result["backup_path"],
            "backup_verified": True,
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            f"Failed to delete report #{report_id}: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not delete the report.",
        )


# --------------------------------------------------
# Retrieve saved observations
# --------------------------------------------------

@app.get("/observations")
def get_observations(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    try:
        with database_connection() as connection:
            total = connection.execute(
                "SELECT COUNT(*) FROM observations"
            ).fetchone()[0]

            rows = connection.execute(
                """
                SELECT
                    observations.id, observations.image_filename, observations.source,
                    observations.observed_at, observations.created_at,
                    observations.latitude, observations.longitude, observations.gps_accuracy,
                    observations.location_status, observations.image_width, observations.image_height,
                    observations.confidence_threshold, observations.pothole_count,
                    observations.average_confidence, observations.detections_json,
                    reports.id AS report_id
                FROM observations
                LEFT JOIN reports ON reports.observation_id = observations.id
                ORDER BY observations.observed_at DESC, observations.id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()

        observations = []

        for row in rows:
            try:
                detections = json.loads(row["detections_json"])
            except (TypeError, json.JSONDecodeError):
                detections = []

            observations.append({
                "id": row["id"],
                "image_filename": row["image_filename"],
                "source": row["source"],
                "observed_at": row["observed_at"],
                "created_at": row["created_at"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "gps_accuracy": row["gps_accuracy"],
                "location_status": row["location_status"],
                "image_width": row["image_width"],
                "image_height": row["image_height"],
                "confidence_threshold": row["confidence_threshold"],
                "pothole_count": row["pothole_count"],
                "average_confidence": row["average_confidence"],
                "detections": detections,
                "is_reported": row["report_id"] is not None,
                "report_id": row["report_id"],
            })

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(observations) < total,
            "observations": observations,
        }

    except Exception as exc:
        print(
            f"Failed to retrieve observations: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve saved observations.",
        )


@app.get("/observations/{observation_id}")
def get_observation(observation_id: int):
    if observation_id < 1:
        raise HTTPException(
            status_code=400,
            detail="Observation ID must be a positive integer.",
        )

    try:
        with database_connection() as connection:
            row = connection.execute(
                """
                SELECT
                    observations.id, observations.image_filename, observations.source,
                    observations.observed_at, observations.created_at,
                    observations.latitude, observations.longitude, observations.gps_accuracy,
                    observations.location_status, observations.image_width, observations.image_height,
                    observations.confidence_threshold, observations.pothole_count,
                    observations.average_confidence, observations.detections_json,
                    reports.id AS report_id
                FROM observations
                LEFT JOIN reports ON reports.observation_id = observations.id
                WHERE observations.id = ?
                """,
                (observation_id,),
            ).fetchone()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Observation not found.",
            )

        try:
            detections = json.loads(row["detections_json"])
        except (TypeError, json.JSONDecodeError):
            detections = []

        return {
            "id": row["id"],
            "image_filename": row["image_filename"],
            "source": row["source"],
            "observed_at": row["observed_at"],
            "created_at": row["created_at"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "gps_accuracy": row["gps_accuracy"],
            "location_status": row["location_status"],
            "image_width": row["image_width"],
            "image_height": row["image_height"],
            "confidence_threshold": row["confidence_threshold"],
            "pothole_count": row["pothole_count"],
            "average_confidence": row["average_confidence"],
            "detections": detections,
            "is_reported": row["report_id"] is not None,
            "report_id": row["report_id"],
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            f"Failed to retrieve observation #{observation_id}: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve the saved observation.",
        )


# --------------------------------------------------
# Delete saved observations
# --------------------------------------------------

@app.delete("/observations/{observation_id}")
def delete_observation(observation_id: int):
    """
    Back up one observation, all linked reports, and available images before
    deleting the observation. The database's ON DELETE CASCADE then removes
    the linked report rows.
    """

    if observation_id < 1:
        raise HTTPException(
            status_code=400,
            detail="Observation ID must be a positive integer.",
        )

    try:
        with database_connection() as connection:
            observation_row = connection.execute(
                """
                SELECT *
                FROM observations
                WHERE id = ?
                """,
                (observation_id,),
            ).fetchone()

            if observation_row is None:
                raise HTTPException(
                    status_code=404,
                    detail="Observation not found.",
                )

            report_rows = connection.execute(
                """
                SELECT *
                FROM reports
                WHERE observation_id = ?
                ORDER BY id
                """,
                (observation_id,),
            ).fetchall()

            observation_record = dict(observation_row)
            report_records = [
                dict(report_row) for report_row in report_rows
            ]

        # Back up all related records and images before any deletion.
        backup_result = create_backup_or_cancel_deletion(
            operation="observation",
            target_id=observation_id,
            observation_records=[observation_record],
            report_records=report_records,
        )

        with database_connection() as connection:
            current_observation = connection.execute(
                """
                SELECT id, image_filename, image_path
                FROM observations
                WHERE id = ?
                """,
                (observation_id,),
            ).fetchone()

            if current_observation is None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "The observation changed before deletion. "
                        "The backup was retained, but no observation was deleted."
                    ),
                )

            connection.execute(
                "DELETE FROM observations WHERE id = ?",
                (observation_id,),
            )

        deleted_files, cleanup_warnings = (
            delete_observation_image_files([current_observation])
        )

        print(
            f"Observation #{observation_id} and "
            f"{len(report_records)} linked report(s) deleted after "
            f"verified backup {backup_result['backup_id']}."
        )

        return {
            "success": True,
            "message": f"Observation #{observation_id} deleted.",
            "deleted_observations": 1,
            "deleted_reports": len(report_records),
            "deleted_files": deleted_files,
            "cleanup_warnings": cleanup_warnings,
            "backup_id": backup_result["backup_id"],
            "backup_path": backup_result["backup_path"],
            "backup_verified": True,
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            f"Failed to delete observation #{observation_id}: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not delete the observation.",
        )


@app.delete("/observations")
def delete_all_observations():
    """
    Back up every observation, every linked report, and all available images
    before deleting all History observations.
    """

    try:
        with database_connection() as connection:
            observation_rows = connection.execute(
                """
                SELECT *
                FROM observations
                ORDER BY id
                """
            ).fetchall()

            if not observation_rows:
                return {
                    "success": True,
                    "message": "There are no observations to delete.",
                    "deleted_observations": 0,
                    "deleted_reports": 0,
                    "deleted_files": 0,
                    "cleanup_warnings": [],
                    "backup_id": None,
                    "backup_path": None,
                    "backup_verified": None,
                }

            report_rows = connection.execute(
                """
                SELECT reports.*
                FROM reports
                INNER JOIN observations
                    ON observations.id = reports.observation_id
                ORDER BY reports.id
                """
            ).fetchall()

            observation_records = [
                dict(row) for row in observation_rows
            ]
            report_records = [
                dict(row) for row in report_rows
            ]

        # The complete backup must be verified before bulk deletion begins.
        backup_result = create_backup_or_cancel_deletion(
            operation="all_observations",
            target_id="all",
            observation_records=observation_records,
            report_records=report_records,
        )

        with database_connection() as connection:
            # Recheck the target set before deletion. If it changed, do not
            # perform a bulk delete using a potentially incomplete backup.
            current_ids = [
                row["id"]
                for row in connection.execute(
                    "SELECT id FROM observations ORDER BY id"
                ).fetchall()
            ]
            backed_up_ids = sorted(
                row["id"] for row in observation_records
            )

            if current_ids != backed_up_ids:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "The History records changed while the backup "
                        "was being created. The backup was retained, "
                        "but no observations were deleted. Please retry."
                    ),
                )

            connection.execute(
                "DELETE FROM observations"
            )

        deleted_files, cleanup_warnings = (
            delete_observation_image_files(observation_records)
        )

        print(
            f"Deleted {len(observation_records)} observations and "
            f"{len(report_records)} linked reports after verified backup "
            f"{backup_result['backup_id']}."
        )

        return {
            "success": True,
            "message": "All observations deleted.",
            "deleted_observations": len(observation_records),
            "deleted_reports": len(report_records),
            "deleted_files": deleted_files,
            "cleanup_warnings": cleanup_warnings,
            "backup_id": backup_result["backup_id"],
            "backup_path": backup_result["backup_path"],
            "backup_verified": True,
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            f"Failed to delete all observations: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not delete all observations.",
        )


# --------------------------------------------------
# Retrieve original and annotated observation images
# --------------------------------------------------

@app.get("/observations/{observation_id}/image")
def get_observation_image(observation_id: int):
    if observation_id < 1:
        raise HTTPException(
            status_code=400,
            detail="Observation ID must be a positive integer.",
        )

    try:
        with database_connection() as connection:
            row = connection.execute(
                """
                SELECT image_path, image_filename
                FROM observations
                WHERE id = ?
                """,
                (observation_id,),
            ).fetchone()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Observation not found.",
            )

        image_path = get_safe_observation_path(row["image_path"])

        if not image_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Observation image file is missing.",
            )

        media_type, _ = mimetypes.guess_type(
            row["image_filename"]
        )

        return FileResponse(
            path=image_path,
            media_type=media_type or "application/octet-stream",
            headers={"Content-Disposition": "inline"},
        )

    except HTTPException:
        raise

    except Exception as exc:
        print(
            f"Failed to retrieve observation image #{observation_id}: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve observation image.",
        )


@app.get("/observations/{observation_id}/annotated-image")
def get_annotated_observation_image(observation_id: int):
    if observation_id < 1:
        raise HTTPException(
            status_code=400,
            detail="Observation ID must be a positive integer.",
        )

    try:
        with database_connection() as connection:
            row = connection.execute(
                """
                SELECT image_path, image_filename, detections_json
                FROM observations
                WHERE id = ?
                """,
                (observation_id,),
            ).fetchone()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Observation not found.",
            )

        original_path = get_safe_observation_path(
            row["image_path"]
        )

        if not original_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Original observation image is missing.",
            )

        annotated_filename = get_annotated_filename(
            row["image_filename"]
        )

        annotated_path = (
            OBSERVATIONS_DIR / annotated_filename
        ).resolve()

        try:
            annotated_path.relative_to(
                OBSERVATIONS_DIR.resolve()
            )
        except ValueError:
            raise HTTPException(
                status_code=404,
                detail="Annotated image not found.",
            )

        try:
            detections = json.loads(row["detections_json"])
        except (TypeError, json.JSONDecodeError):
            detections = []

        if not isinstance(detections, list):
            detections = []

        # Regenerate so observations made with the previous style are updated.
        create_annotated_image_from_detections(
            original_path,
            annotated_path,
            detections,
        )

        media_type, _ = mimetypes.guess_type(
            annotated_filename
        )

        return FileResponse(
            path=annotated_path,
            media_type=media_type or "application/octet-stream",
            headers={"Content-Disposition": "inline"},
        )

    except HTTPException:
        raise

    except Exception as exc:
        print(
            f"Failed to retrieve annotated image for observation "
            f"#{observation_id}: {type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve annotated observation image.",
        )


# --------------------------------------------------
# Image detection and observation storage
# --------------------------------------------------

@app.post("/detect")
async def detect_potholes(
    file: UploadFile = File(...),
    confidence: float = Query(
        default=DEFAULT_CONFIDENCE,
        ge=0.10,
        le=0.90,
        description="Minimum detection confidence threshold.",
    ),
    source: str = Form(default="gallery"),
    observed_at: str | None = Form(default=None),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    gps_accuracy: float | None = Form(default=None),
    location_status: str = Form(default="Not provided"),
):
    model = getattr(app.state, "model", None)

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="YOLO model is not loaded.",
        )

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG, WEBP, or BMP image.",
        )

    if source not in {"camera", "gallery"}:
        raise HTTPException(
            status_code=400,
            detail="Source must be either camera or gallery.",
        )

    if latitude is not None and not -90 <= latitude <= 90:
        raise HTTPException(
            status_code=400,
            detail="Latitude must be between -90 and 90.",
        )

    if longitude is not None and not -180 <= longitude <= 180:
        raise HTTPException(
            status_code=400,
            detail="Longitude must be between -180 and 180.",
        )

    if gps_accuracy is not None and gps_accuracy < 0:
        raise HTTPException(
            status_code=400,
            detail="GPS accuracy cannot be negative.",
        )

    saved_image_path = None
    saved_annotated_image_path = None

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="The uploaded image is empty.",
            )

        try:
            with Image.open(io.BytesIO(contents)) as uploaded_image:
                uploaded_image.load()
                transposed_image = ImageOps.exif_transpose(uploaded_image)
                image = transposed_image.convert("RGB")

        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid image.",
            )

        inference_device = getattr(app.state, "device", None)
        if inference_device is None:
            inference_device = resolve_inference_device()

        results = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=confidence,
            device=inference_device,
            verbose=False,
        )

        result = results[0]
        detections = []

        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().tolist()
                )

                detections.append({
                    "label": "pothole",
                    "confidence": round(
                        float(box.conf[0].item()), 4
                    ),
                    "bounding_box": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                    },
                })

        average_confidence = (
            round(
                sum(
                    item["confidence"] for item in detections
                ) / len(detections),
                4,
            )
            if detections
            else None
        )

        if observed_at:
            try:
                parsed_observed_at = datetime.fromisoformat(
                    observed_at.replace("Z", "+00:00")
                )

                if parsed_observed_at.tzinfo is None:
                    parsed_observed_at = (
                        parsed_observed_at.replace(
                            tzinfo=timezone.utc
                        )
                    )

                observed_at = parsed_observed_at.isoformat()

            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid observation timestamp.",
                )

        else:
            observed_at = datetime.now(timezone.utc).isoformat()

        created_at = datetime.now(timezone.utc).isoformat()

        image_id = uuid.uuid4().hex
        image_extension = ALLOWED_CONTENT_TYPES[
            file.content_type
        ]

        saved_filename = f"{image_id}{image_extension}"
        annotated_filename = get_annotated_filename(
            saved_filename
        )

        OBSERVATIONS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        saved_image_path = (
            OBSERVATIONS_DIR / saved_filename
        )

        saved_annotated_image_path = (
            OBSERVATIONS_DIR / annotated_filename
        )

        # Keep the original uploaded image unchanged.
        saved_image_path.write_bytes(contents)

        # Generate the annotated image.
        create_annotated_image_from_detections(
            saved_image_path,
            saved_annotated_image_path,
            detections,
        )

        with database_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO observations (
                    image_filename, image_path, source,
                    observed_at, created_at,
                    latitude, longitude, gps_accuracy,
                    location_status, image_width, image_height,
                    confidence_threshold, pothole_count,
                    average_confidence, detections_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    saved_filename,
                    str(
                        saved_image_path.relative_to(
                            PROJECT_ROOT
                        )
                    ),
                    source,
                    observed_at,
                    created_at,
                    latitude,
                    longitude,
                    gps_accuracy,
                    location_status,
                    result.orig_shape[1],
                    result.orig_shape[0],
                    confidence,
                    len(detections),
                    average_confidence,
                    json.dumps(detections),
                ),
            )

            observation_id = cursor.lastrowid

        print(
            f"Observation #{observation_id} saved successfully. "
            f"Potholes detected: {len(detections)}"
        )

        return {
            "observation_id": observation_id,
            "filename": file.filename,
            "image_width": result.orig_shape[1],
            "image_height": result.orig_shape[0],
            "confidence_threshold": confidence,
            "pothole_count": len(detections),
            "average_confidence": average_confidence,
            "detections": detections,
        }

    except HTTPException:
        if saved_image_path and saved_image_path.exists():
            saved_image_path.unlink()

        if (
            saved_annotated_image_path
            and saved_annotated_image_path.exists()
        ):
            saved_annotated_image_path.unlink()

        raise

    except Exception as exc:
        if saved_image_path and saved_image_path.exists():
            saved_image_path.unlink()

        if (
            saved_annotated_image_path
            and saved_annotated_image_path.exists()
        ):
            saved_annotated_image_path.unlink()

        print(
            f"Detection failed: {type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Detection failed. Check the API terminal for details.",
        )

    finally:
        await file.close()
