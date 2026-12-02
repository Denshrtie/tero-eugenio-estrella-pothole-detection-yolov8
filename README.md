# Pothole Detection and GPS-Assisted Mapping System Using YOLOv8

## Project Overview
This project implements a distributed road-hazard inspection and mapping platform that pairs an Expo/React Native mobile application with a GPU-accelerated Python FastAPI inference service powered by Ultralytics YOLOv8s. Operators can capture individual road photographs or upload existing gallery images, run automated pothole detection, attach smartphone GPS coordinates to camera captures, and visualize georeferenced observations on an interactive OpenStreetMap view.

## Main Features
- **Single-Photo Camera Capture & Gallery Upload:** Supports discrete on-demand camera capture (`launchCameraAsync`) and existing image selection (`launchImageLibraryAsync`).
- **Configurable Detection Threshold:** Interactive confidence slider from `10%` to `90%` (default `25%`).
- **GPU-Accelerated YOLOv8s Inference:** FastAPI `/detect` endpoint executes YOLOv8s at `640 x 640` resolution with EXIF orientation normalization and Pillow bounding-box rendering.
- **GPS-Assisted Mapping:** Captures smartphone latitude, longitude, and horizontal accuracy for camera observations (`null` GPS status for gallery uploads) and displays hazard pins via Leaflet `1.9.4` and OpenStreetMap tiles.
- **Observation History & Saved Reports:** Persists detection records and saved hazard reports in SQLite (`observations.db`), including deletion backups and restoration support.

## System Architecture
1. **Mobile Client (`mobile/`):** Built with Expo, React Native, and TypeScript (`Home`, `Detect`, `Map`, `Reports`, `History`, and `Observation Details` screens).
2. **Private Network Overlay:** Uses Tailscale VPN (`100.64.0.0/10` CGNAT address space) or local network routing to connect the mobile device to the host workstation on port `8000`.
3. **Backend Service (`backend/`):** Python FastAPI service hosting Ultralytics YOLOv8s, Pillow visual annotation, and SQLite persistence.

See [`docs/architecture.png`](docs/architecture.png) and [`docs/SYSTEM_AND_EVALUATION.md`](docs/SYSTEM_AND_EVALUATION.md) for details.

## Technology Stack
- **Mobile:** Expo (`~58`), React Native (`0.88.1`), TypeScript, `expo-image-picker`, `expo-location`, `react-native-webview`, Leaflet `1.9.4`
- **Backend:** Python `3.11`, FastAPI `0.162.0`, Uvicorn `0.54.0`, Ultralytics `8.4.184`, PyTorch `2.7.0` (CUDA `12.6`), Pillow `12.3.0`, SQLite3
- **Networking:** Tailscale VPN (or local LAN)

## Repository Structure
```text
pothole-detection-gps-yolov8/
├── README.md
├── LICENSE
├── .gitignore
├── backend/
│   ├── main.py
│   ├── database.py
│   ├── backup_service.py
│   ├── requirements.txt
│   └── .env.example
├── mobile/
│   ├── src/
│   ├── assets/
│   ├── package.json
│   ├── package-lock.json
│   ├── app.json
│   ├── eas.json
│   ├── tsconfig.json
│   ├── .gitignore
│   └── .env.example
├── model/
│   ├── args.yaml
│   ├── dataset.example.yaml
│   └── README.md
├── scripts/
│   ├── train_experiment_c.py
│   ├── evaluate_phase17_experiment_c.py
│   ├── analyze_phase9.py
│   └── test_backend_*.py
└── docs/
    ├── architecture.png
    └── SYSTEM_AND_EVALUATION.md
```

## Prerequisites
- Python `3.11+` (NVIDIA GPU with CUDA `12.6` recommended for GPU inference)
- Node.js `18+` and npm
- Expo Go or Android development build on a physical device or emulator
- Tailscale (optional, for remote mobile-to-workstation tunneling)

## Installation Instructions

### Backend Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 1. GPU setup (recommended; matches verified CUDA 12.6 environment):
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
#    (For CPU-only environments, omit --index-url above; note that backend/main.py
#     passes device=0 in /detect and scripts/train_experiment_c.py passes device=0,
#     both of which require a CUDA-capable NVIDIA GPU.)

# 2. Install remaining backend & evaluation dependencies:
pip install -r backend/requirements.txt
```

### Mobile Application Setup
```bash
cd mobile
npm install
```

## Model-Weight Placement and Configuration
The trained YOLOv8s checkpoint (`best.pt`, ~22.5 MB) is **not** included in this repository. Before starting the backend, place your trained `best.pt` file at:

```text
runs/phase7/experiment_c_core_yolov8s/weights/best.pt
```

`backend/main.py` loads this path directly (no environment-variable override is implemented). If `best.pt` is missing, FastAPI startup (`lifespan`) raises `FileNotFoundError` and the server will not start.

### Dataset Configuration (`model/dataset.example.yaml` -> `reports/phase6_core.yaml`)
Training (`scripts/train_experiment_c.py`) and evaluation (`scripts/evaluate_phase17_experiment_c.py`) expect `reports/phase6_core.yaml`. `model/dataset.example.yaml` contains the exact same keys (`path`, `train`, `val`, `test`, `names`) with `path: ./datasets/final/phase5/core`. After placing the prepared Core Benchmark dataset under `datasets/final/phase5/core/`, copy it from the repository root:

```bash
# Windows PowerShell:
New-Item -ItemType Directory -Force reports; Copy-Item model/dataset.example.yaml reports/phase6_core.yaml
# Linux / macOS:
mkdir -p reports && cp model/dataset.example.yaml reports/phase6_core.yaml
```

See [`model/README.md`](model/README.md) for full retraining instructions.

### Fresh Clone Limitations (Without Excluded Weights & Datasets)
- **Backend Server & `/detect`:** Cannot boot until `runs/phase7/experiment_c_core_yolov8s/weights/best.pt` is supplied.
- **Training & Benchmark Evaluation:** `scripts/train_experiment_c.py` and `scripts/evaluate_phase17_experiment_c.py` require the prepared Core Benchmark dataset (`datasets/final/phase5/core/`) and `reports/phase6_core.yaml`.
- **Automated Tests:** `scripts/test_backend_report_creation.py`, `scripts/test_backend_deletions.py`, and `scripts/test_backend_restore.py` run standalone on a fresh clone; `scripts/test_backend_detection.py` cleanly skips if `best.pt` is absent.

## Environment Variable Configuration
Copy `mobile/.env.example` to `mobile/.env` and set your backend URL:

```env
EXPO_PUBLIC_API_BASE_URL=http://<YOUR_TAILSCALE_OR_LAN_IP>:8000
```

Optionally review `backend/.env.example` for backend host/port reference.

## Launching the Backend
From the repository root:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Verify health at `http://localhost:8000/health` (SQLite tables are initialized automatically at `backend/data/observations.db`).

## Launching the Mobile Application
From `mobile/`:

```bash
npx expo start
```

Scan the QR code in Expo Go (or launch on Android emulator) while connected to the same Tailscale or LAN network as the backend.

## Important System Limitations
- **Discrete Single-Image Workflow Only:** The application supports individual camera photo capture or gallery image upload. It does **not** perform continuous camera tracking, live video streaming, or automated frame-by-frame monitoring.
- **Approximate GPS Localization:** Recorded coordinates reflect consumer smartphone GPS horizontal-accuracy estimates (`3.79 m` to `22.47 m` across the 26 camera captures in the 28-record retained field database; earlier 5-record subset: `13.33 m` to `20.00 m`), providing street-level rather than lane-level precision.
- **Unverified Field Outputs:** Detections logged during field usage represent automated model predictions and are not independently verified ground-truth annotations.
- **Challenging Visual Conditions:** Performance may degrade on water-filled depressions, heavy shadows, low-light/nighttime roads, or dark asphalt patches.

## Dataset Acknowledgments and References
This project used four public pothole datasets for curation and benchmarking (not redistributed in this repository; please obtain them from their original sources):
- Kaggle Pothole Dataset (PASCAL VOC XML)
- Jaygala Pothole Dataset (YOLO format)
- Mendeley Pothole Dataset
- Roboflow Universe Pothole Dataset (reserved separately; excluded from Core Benchmark evaluation)

Core framework references:
- Jocher, G., Chaurasia, A., & Qiu, J. (2023–2026). *Ultralytics YOLOv8*. https://github.com/ultralytics/ultralytics
- FastAPI, Expo / React Native, Leaflet, OpenStreetMap contributors, and Tailscale.

## License
This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See the root [`LICENSE`](LICENSE) file for the full license text.

### Third-Party Software and Assets
Third-party libraries, frameworks, fonts, map data, and template assets remain subject to their respective licenses and attribution requirements (not all dependencies or assets are licensed under AGPL-3.0):
- **Ultralytics (`ultralytics==8.4.184`):** Dual-licensed under AGPL-3.0 and the Ultralytics Enterprise License.
- **Python Backend Libraries:** `fastapi`, `pydantic`, `PyYAML` (`MIT`); `pillow` (`MIT-CMU`); `uvicorn`, `torch`, `httpx` (`BSD-3-Clause`); `torchvision` (`BSD`); `python-multipart` (`Apache-2.0`); `numpy` (`BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`); `matplotlib` and `scipy` (respective PSF/BSD-style licenses).
- **Mobile & UI Stack:** `expo`, `react`, `react-native`, `expo-router`, `@expo/vector-icons` (`MIT`), `typescript` (`Apache-2.0`), and Google Fonts packages `@expo-google-fonts/inter` and `@expo-google-fonts/space-grotesk` (`MIT AND OFL-1.1`).
- **Maps & Tiles:** Leaflet (`1.9.4`, loaded at runtime via unpkg CDN) and OpenStreetMap standard raster tiles (`© OpenStreetMap contributors`, ODbL).
- **Template & Branding Assets:** Included Expo/React template assets in `mobile/assets/` retain their original upstream copyright/license notices (`Copyright (c) 2015-present 650 Industries, Inc. (aka Expo)`).
