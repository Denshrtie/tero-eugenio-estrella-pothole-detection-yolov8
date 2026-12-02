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

## Quick Start

### A. Prerequisites
- **Required:**
  - Python `3.11+`
  - Node.js `18+` and `npm`
  - Git
  - Expo Go (or an Android development build) on a physical device or emulator
- **Optional (for GPU Acceleration):**
  - NVIDIA GPU with CUDA-compatible drivers and PyTorch CUDA (`12.6` verified)
  - Tailscale (for remote mobile-to-workstation tunneling outside the same LAN)

> **Automatic CPU/GPU Selection:** `backend/main.py` automatically selects CUDA (`cuda:0`) when supported by the installed PyTorch environment and falls back to `cpu` on computers without NVIDIA GPUs. No source-code edits are required.

### B. Clone the Repository
```bash
git clone https://github.com/Denshrtie/tero-eugenio-estrella-pothole-detection-yolov8.git
cd tero-eugenio-estrella-pothole-detection-yolov8
```

### C. Backend Setup
1. **Create and activate a Python virtual environment:**
   ```powershell
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   # source .venv/bin/activate
   ```
2. **Install Python dependencies:**
   ```bash
   # Optional: for NVIDIA GPU acceleration (CUDA 12.6 verified):
   pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126

   # Install all backend dependencies (works for CPU-only or GPU):
   pip install -r backend/requirements.txt
   ```
3. **Download and place `best.pt`:**
   - The trained YOLOv8s checkpoint (`best.pt`) is **not** included in the source-code repository.
   - Download `best.pt` (`22,511,722` bytes / `21.47 MB`, SHA-256 `1521d8f98cac6272f216caa3da6a10bfef2137e0375ea80c089f55ab2edee19b`) from the project's **GitHub Releases** page and place it at:
     ```text
     runs/phase7/experiment_c_core_yolov8s/weights/best.pt
     ```
   - `backend/main.py` checks this path during startup (`lifespan`) and raises `FileNotFoundError` if `best.pt` is missing.
4. **Configure the inference device (optional):**
   - By default (`INFERENCE_DEVICE=auto`), the backend logs `Inference device selected: cuda:0 (...)` or `cpu` at startup.
   - To force CPU or a specific CUDA index (see `backend/.env.example`):
     ```powershell
     # Windows PowerShell (force CPU):
     $env:INFERENCE_DEVICE = "cpu"
     ```
     ```bash
     # Linux / macOS (force CPU):
     export INFERENCE_DEVICE=cpu
     ```
5. **Start the FastAPI backend:**
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
   Verify health at `http://localhost:8000/health` (SQLite tables are initialized automatically at `backend/data/observations.db`).

### D. Mobile Setup
1. **Enter `mobile/` and install dependencies:**
   ```bash
   cd mobile
   npm install
   ```
2. **Create `mobile/.env` from the template:**
   ```powershell
   # Windows PowerShell:
   Copy-Item .env.example .env
   ```
   ```bash
   # Linux / macOS:
   cp .env.example .env
   ```
3. **Configure `EXPO_PUBLIC_API_BASE_URL`:**
   Edit `mobile/.env` and set it to the backend computer's reachable LAN or Tailscale address (illustrative example):
   ```env
   EXPO_PUBLIC_API_BASE_URL=http://192.168.1.100:8000
   ```
   > **Important:** Always restart Expo after creating or modifying `mobile/.env`.
4. **Start Expo:**
   ```bash
   npx expo start
   ```
   (Equivalent package scripts in `mobile/package.json`: `npm start`, `npm run android`, `npm run web`.)

### E. Network Configuration
- The mobile device and backend workstation must be able to reach each other over the same **LAN** or **Tailscale** network, with Windows/OS firewall allowing inbound TCP port `8000` to Uvicorn (`--host 0.0.0.0`).
- **Do not use `localhost` or `127.0.0.1` on a physical phone:** On a mobile device, `localhost` refers to the phone itself, not the computer running FastAPI. Always use the computer's LAN IP (e.g., `192.168.x.x`) or Tailscale IP (`100.x.x.x`).

### F. Troubleshooting
- **Missing `best.pt` (`FileNotFoundError` at backend startup):** Download `best.pt` from the GitHub Releases page and verify its exact location is `runs/phase7/experiment_c_core_yolov8s/weights/best.pt`.
- **CUDA unavailable:** On machines without an NVIDIA GPU or CUDA driver, the backend automatically falls back to `cpu`. If `INFERENCE_DEVICE=0` or `cuda` was set without CUDA support, it logs a warning and falls back to `cpu`.
- **Backend connection refused / request timeout on phone:** Confirm `uvicorn backend.main:app --host 0.0.0.0 --port 8000` is running, verify `http://<BACKEND_IP>:8000/health` from the phone's browser, and allow port `8000` in the host firewall.
- **Incorrect backend URL:** Ensure `mobile/.env` defines `EXPO_PUBLIC_API_BASE_URL` (with `http://` and `:8000`, no trailing slash) and restart Expo (`npx expo start -c`).
- **Missing Python packages:** Confirm the virtual environment (`.venv`) is activated before running `pip install -r backend/requirements.txt` and `uvicorn`.
- **Expo dependency installation errors:** Confirm Node.js `18+` is installed, run `npm install` inside `mobile/` (not the repo root), and retry with `npx expo install` if peer versions mismatch.

### G. Retraining and Re-evaluation
Downloading datasets and preparing dataset splits are **only** required if you want to retrain or re-evaluate the model—not to run the application with `best.pt`.

Training (`scripts/train_experiment_c.py`) and evaluation (`scripts/evaluate_phase17_experiment_c.py`) expect `reports/phase6_core.yaml` and the prepared Core Benchmark dataset under `datasets/final/phase5/core/`:

```powershell
# Windows PowerShell:
New-Item -ItemType Directory -Force reports; Copy-Item model/dataset.example.yaml reports/phase6_core.yaml
```
```bash
# Linux / macOS:
mkdir -p reports && cp model/dataset.example.yaml reports/phase6_core.yaml
```

See [`model/README.md`](model/README.md) for full retraining details.

### Fresh Clone Limitations (Without Excluded Weights & Datasets)
- **Backend Server & `/detect`:** Cannot boot until `runs/phase7/experiment_c_core_yolov8s/weights/best.pt` is supplied.
- **Training & Benchmark Evaluation:** `scripts/train_experiment_c.py` and `scripts/evaluate_phase17_experiment_c.py` require the prepared Core Benchmark dataset (`datasets/final/phase5/core/`) and `reports/phase6_core.yaml`.
- **Automated Tests:** `scripts/test_backend_report_creation.py`, `scripts/test_backend_deletions.py`, and `scripts/test_backend_restore.py` run standalone on a fresh clone; `scripts/test_backend_detection.py` cleanly skips if `best.pt` is absent.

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
