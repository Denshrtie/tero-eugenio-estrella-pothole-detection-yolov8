from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "reports" / "phase6_core.yaml"
OUTPUT = ROOT / "runs" / "phase7" / "experiment_c_core_yolov8s"
WEIGHTS = OUTPUT / "weights" / "last.pt"


def validate_dataset():
    if not DATA.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA}")

    with DATA.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Invalid dataset YAML.")

    for field in ("path", "train", "val", "test", "names"):
        if field not in config:
            raise ValueError(f"Missing dataset field: {field}")

    dataset_root = Path(config["path"])
    if not dataset_root.is_absolute():
        dataset_root = (ROOT / dataset_root).resolve()

    for split in ("train", "val", "test"):
        split_path = Path(config[split])
        if not split_path.is_absolute():
            split_path = dataset_root / split_path

        if split_path.suffix.lower() == ".txt":
            if not split_path.is_file():
                raise FileNotFoundError(f"{split} list missing: {split_path}")
        elif not split_path.is_dir():
            raise FileNotFoundError(f"{split} directory missing: {split_path}")

    print("Dataset validation: PASSED")
    print(f"Dataset: {DATA}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume Experiment C from its last.pt checkpoint."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without training."
    )
    args = parser.parse_args()

    try:
        validate_dataset()

        print(f"Output: {OUTPUT}")
        print("Epochs: 100")
        print("Batch size: 8")
        print("Image size: 640")
        print("Device: 0 (CUDA GPU)")
        print("Checkpoint saving: enabled")
        print("Additional checkpoint interval: 10 epochs")

        if args.dry_run:
            print("\nDRY RUN PASSED. No training started.")
            return 0

        if args.resume:
            if not WEIGHTS.is_file():
                raise FileNotFoundError(
                    f"Cannot resume; checkpoint not found: {WEIGHTS}"
                )

            print(f"\nResuming from: {WEIGHTS}")
            model = YOLO(str(WEIGHTS))
            model.train(resume=True)

        else:
            if OUTPUT.exists():
                raise FileExistsError(
                    "Experiment C output already exists. "
                    "Do not overwrite it. Inspect the run first."
                )

            print("\nStarting Experiment C from pretrained YOLOv8s.")
            model = YOLO("yolov8s.pt")

            model.train(
                data=str(DATA),
                project=str(ROOT / "runs" / "phase7"),
                name="experiment_c_core_yolov8s",
                epochs=100,
                imgsz=640,
                batch=8,
                patience=20,
                workers=0,
                device=0,
                cache=False,
                plots=True,
                save=True,
                save_period=10,
                seed=42,
                deterministic=True,
                amp=True,
                pretrained=True,
                close_mosaic=10,
                exist_ok=False,
            )

        print("\nExperiment C training process finished.")
        print(f"Output directory: {OUTPUT}")
        return 0

    except KeyboardInterrupt:
        print(
            "\nTraining interrupted. Check the last.pt checkpoint "
            "before attempting to resume.",
            file=sys.stderr
        )
        return 130

    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
