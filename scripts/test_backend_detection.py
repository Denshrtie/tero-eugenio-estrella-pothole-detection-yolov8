import asyncio
import gc
import io
import json
import os
import tempfile
from pathlib import Path

import httpx
from PIL import Image
from ultralytics import YOLO

import backend.database as db
import backend.main as api


def load_test_image_bytes() -> tuple[bytes, str]:
    """Load an image from POTHOLE_TEST_IMAGE if set, or create a temporary 640x640 RGB JPEG."""
    custom_path = os.getenv("POTHOLE_TEST_IMAGE")
    if custom_path:
        img_path = Path(custom_path)
        if not img_path.is_file():
            raise FileNotFoundError(f"POTHOLE_TEST_IMAGE not found: {img_path}")
        return img_path.read_bytes(), f"custom image ({img_path})"

    buf = io.BytesIO()
    Image.new("RGB", (640, 640), color=(90, 90, 90)).save(buf, format="JPEG", quality=90)
    return buf.getvalue(), "generated temporary 640x640 RGB JPEG"


async def run_test():
    if not api.MODEL_PATH.is_file():
        print(
            f"SKIPPED: YOLO checkpoint not found at {api.MODEL_PATH}.\n"
            "Model weights are excluded from Git; place best.pt at the expected path "
            "to run live /detect integration checks."
        )
        return

    original_database_path = db.DATABASE_PATH
    original_project_root = api.PROJECT_ROOT
    original_observations_dir = api.OBSERVATIONS_DIR
    original_model = getattr(api.app.state, "model", None)

    try:
        with tempfile.TemporaryDirectory(prefix="pothole_detection_test_") as temp:
            temp_root = Path(temp)
            test_project = temp_root / "project"
            test_observations = (
                test_project / "backend" / "uploads" / "observations"
            )

            test_project.mkdir(parents=True)
            test_observations.mkdir(parents=True)

            db.DATABASE_PATH = temp_root / "test_observations.db"
            api.PROJECT_ROOT = test_project
            api.OBSERVATIONS_DIR = test_observations

            db.initialize_database()

            image_bytes, image_desc = load_test_image_bytes()
            print(f"Using test input: {image_desc}")

            print("Loading the actual YOLO model...")
            api.app.state.model = YOLO(str(api.MODEL_PATH))
            print("YOLO model loaded.")

            transport = httpx.ASGITransport(app=api.app)

            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:

                response = await client.post(
                    "/detect?confidence=0.25",
                    files={
                        "file": (
                            "test_pothole.jpg",
                            image_bytes,
                            "image/jpeg",
                        )
                    },
                    data={
                        "source": "gallery",
                        "observed_at": "2026-11-08T10:00:00+08:00",
                        "location_status": "Not provided",
                    },
                )

                assert response.status_code == 200, (
                    f"Detection failed: {response.status_code} "
                    f"{response.text}"
                )

                result = response.json()

                required_keys = {
                    "observation_id",
                    "filename",
                    "image_width",
                    "image_height",
                    "confidence_threshold",
                    "pothole_count",
                    "average_confidence",
                    "detections",
                }
                assert required_keys.issubset(result.keys())

                observation_id = result["observation_id"]
                assert isinstance(observation_id, int)
                assert result["image_width"] > 0
                assert result["image_height"] > 0
                assert result["confidence_threshold"] == 0.25
                assert isinstance(result["pothole_count"], int)
                assert isinstance(result["detections"], list)

                print("PASS: YOLO processed the uploaded image.")
                print(f"      Observation ID: {observation_id}")
                print(f"      Image size: {result['image_width']} x {result['image_height']}")
                print(f"      Potholes detected: {result['pothole_count']}")

                with db.database_connection() as connection:
                    row = connection.execute(
                        "SELECT * FROM observations WHERE id = ?",
                        (observation_id,),
                    ).fetchone()

                    assert row is not None
                    saved = dict(row)
                    filename = saved["image_filename"]

                assert result["filename"] == "test_pothole.jpg"
                original_path = test_observations / filename
                annotated_path = (
                    test_observations
                    / api.get_annotated_filename(filename)
                )

                assert original_path.is_file()
                assert annotated_path.is_file()
                assert original_path.stat().st_size > 0
                assert annotated_path.stat().st_size > 0
                assert original_path.read_bytes() == image_bytes

                print("PASS: Original image was saved unchanged.")
                print("PASS: Annotated image was generated and saved.")

                with db.database_connection() as connection:
                    row = connection.execute(
                        """
                        SELECT *
                        FROM observations
                        WHERE id = ?
                        """,
                        (observation_id,),
                    ).fetchone()

                    assert row is not None
                    saved = dict(row)

                    assert saved["image_filename"] == filename
                    assert saved["source"] == "gallery"
                    assert saved["pothole_count"] == result["pothole_count"]
                    assert saved["image_width"] == result["image_width"]
                    assert saved["image_height"] == result["image_height"]

                    stored_detections = json.loads(
                        saved["detections_json"]
                    )
                    assert stored_detections == result["detections"]

                print("PASS: Observation metadata and detections were saved correctly.")

                history_response = await client.get("/observations")
                assert history_response.status_code == 200

                history = history_response.json()
                assert history["total"] == 1
                assert history["observations"][0]["id"] == observation_id

                print("PASS: The new observation appears in History API.")

                detail_response = await client.get(
                    f"/observations/{observation_id}"
                )
                assert detail_response.status_code == 200

                print("PASS: The observation detail endpoint can retrieve it.")

            with db.database_connection() as connection:
                integrity = connection.execute(
                    "PRAGMA integrity_check"
                ).fetchone()[0]

                foreign_key_errors = connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall()

                assert integrity == "ok"
                assert not foreign_key_errors

            print("PASS: Temporary database integrity and foreign keys.")

            print("\nALL YOLO DETECTION INTEGRATION CHECKS PASSED.")

    finally:
        api.app.state.model = original_model
        db.DATABASE_PATH = original_database_path
        api.PROJECT_ROOT = original_project_root
        api.OBSERVATIONS_DIR = original_observations_dir
        gc.collect()


if __name__ == "__main__":
    asyncio.run(run_test())

