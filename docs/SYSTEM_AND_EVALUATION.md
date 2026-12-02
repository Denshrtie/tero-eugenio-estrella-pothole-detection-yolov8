# System Architecture, Database Schema, and Evaluation Summary

## API Endpoints (`backend/main.py`)
- `GET /health`: Returns service health and whether the YOLOv8s model is loaded.
- `POST /detect`: Accepts multipart image upload (`JPEG`, `PNG`, `WEBP`, `BMP`), query confidence threshold (`0.10`–`0.90`, default `0.25`), and optional GPS form fields (`latitude`, `longitude`, `gps_accuracy`, `source`, `observed_at`, `location_status`). Applies EXIF orientation correction, runs YOLOv8s inference at `640x640` (FP32), renders Pillow bounding-box overlays, and persists records to SQLite.
- `GET /observations`, `GET /observations/{id}`, `DELETE /observations/{id}`: Observation history retrieval and deletion with backup snapshots.
- `GET /observations/{id}/image`, `GET /observations/{id}/annotated-image`: Original and annotated image retrieval.
- `GET /reports`, `GET /reports/summary`, `POST /reports`, `DELETE /reports/{id}`: Saved hazard report management.

## SQLite Schema (`backend/database.py`)
Automatically initialized on startup at `backend/data/observations.db` with two tables:
- `observations`: Stores image metadata, source (`camera` or `gallery`), timestamps, optional GPS coordinates and accuracy, `confidence_threshold`, `pothole_count`, `average_confidence`, and `detections_json`.
- `reports`: Stores saved report references linked via `observation_id` (`ON DELETE CASCADE`).

## Benchmark Evaluation Summary (Experiment C)
- **Core Benchmark:** 2,569 canonical images (6,871 annotations): Train `2,055`, Val `256`, Test `258`.
- **Standard mAP (`conf=0.001`, `NMS IoU=0.60`):** Test `mAP@50 = 74.86%`, `mAP@50-95 = 47.01%`; Val `mAP@50 = 78.43%`, `mAP@50-95 = 51.17%`.
- **Operational (`τ=0.25`):** Native Ultralytics (`rect=True`, match IoU `0.45`) Test `P=78.05%`, `R=74.93%`, `F1=76.46%`; Custom Greedy (`rect=False`, match IoU `0.50`) Test `P=73.73%`, `R=73.29%`, `F1=73.51%`.
- **Measured Server-Side Model Inference Latency (Val Split):** `13.76 ms` per image (excludes Pillow annotation, JPEG saving, SQLite commit, and network transit).
