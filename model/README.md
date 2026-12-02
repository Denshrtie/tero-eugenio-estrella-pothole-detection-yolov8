# Model Weights and Configuration

The trained YOLOv8s checkpoint (`best.pt`) is **not included** in this source-code repository.

- **Filename:** `best.pt`
- **File Size:** `22,511,722` bytes (`21.47 MB`)
- **SHA-256:** `1521d8f98cac6272f216caa3da6a10bfef2137e0375ea80c089f55ab2edee19b`

## Required Placement

`backend/main.py` expects the trained checkpoint at:

```text
runs/phase7/experiment_c_core_yolov8s/weights/best.pt
```

relative to the repository root. `backend/main.py` uses this path directly (no environment-variable override is implemented), and **server startup will raise `FileNotFoundError`** inside `lifespan()` if `best.pt` is missing (HTTP `503` in `/detect` is only reached if `app.state.model` is `None`).

## Obtaining or Reproducing the Checkpoint

1. **GitHub Releases Distribution (Recommended):** Download `best.pt` from the project's **GitHub Releases** page, verify its SHA-256 checksum if desired, and place it at `runs/phase7/experiment_c_core_yolov8s/weights/best.pt`.
2. **Retraining from Scratch:**
   - Obtain the public source datasets (Kaggle, Jaygala, Mendeley) and place the prepared Core Benchmark splits (`2,055` train / `256` val / `258` test images and YOLO labels) under `datasets/final/phase5/core/`.
   - Copy `model/dataset.example.yaml` to the exact path expected by `scripts/train_experiment_c.py` and `scripts/evaluate_phase17_experiment_c.py`:

     ```bash
     # Linux / macOS
     mkdir -p reports && cp model/dataset.example.yaml reports/phase6_core.yaml

     # Windows PowerShell
     New-Item -ItemType Directory -Force reports; Copy-Item model/dataset.example.yaml reports/phase6_core.yaml
     ```

   - **YAML Compatibility Note:** `model/dataset.example.yaml` preserves the exact 5 keys (`path`, `train`, `val`, `test`, `names`) of `reports/phase6_core.yaml`, replacing only the original local absolute `path` with the relative path `./datasets/final/phase5/core` (assuming scripts are executed from the repository root).
   - Run training:

     ```bash
     python scripts/train_experiment_c.py
     ```
