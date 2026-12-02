import asyncio
import json
import tempfile
from pathlib import Path

import httpx

from backend import database as db
from backend import main as api


def seed_observation(database_path):
    with db.database_connection() as connection:
        connection.execute(
            """
            INSERT INTO observations (
                id, image_filename, image_path, source,
                observed_at, created_at, latitude, longitude,
                gps_accuracy, location_status, image_width,
                image_height, confidence_threshold, pothole_count,
                average_confidence, detections_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                101,
                "synthetic_test.jpg",
                "observations/synthetic_test.jpg",
                "gallery",
                "2026-11-08T10:00:00+00:00",
                "2026-11-08T10:01:00+00:00",
                14.6000,
                120.9800,
                5.0,
                "available",
                1280,
                720,
                0.25,
                2,
                0.87,
                json.dumps([
                    {"confidence": 0.91},
                    {"confidence": 0.83},
                ]),
            ),
        )


async def run_tests():
    original_database_path = db.DATABASE_PATH

    try:
        with tempfile.TemporaryDirectory(prefix="homezy_reports_test_") as temp:
            temp_path = Path(temp)
            test_database = temp_path / "test_reports.db"

            db.DATABASE_PATH = test_database
            db.initialize_database()
            seed_observation(test_database)

            transport = httpx.ASGITransport(app=api.app)

            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:

                # 1. A valid observation should be saved successfully.
                response = await client.post(
                    "/reports",
                    json={"observation_id": 101},
                )
                assert response.status_code == 201, response.text

                created = response.json()
                assert created["success"] is True
                assert created["report"]["observation_id"] == 101
                assert created["report"]["image_filename"] == "synthetic_test.jpg"
                assert created["report"]["pothole_count"] == 2
                assert len(created["report"]["detections"]) == 2
                print("PASS: A valid observation can be saved to Reports.")

                # 2. Saving the same observation again should be rejected.
                response = await client.post(
                    "/reports",
                    json={"observation_id": 101},
                )
                assert response.status_code == 409, response.text
                print("PASS: Duplicate report creation returns HTTP 409.")

                # 3. A nonexistent observation should be rejected.
                response = await client.post(
                    "/reports",
                    json={"observation_id": 999},
                )
                assert response.status_code == 404, response.text
                print("PASS: A nonexistent observation returns HTTP 404.")

                # 4. A non-positive observation ID should be rejected.
                response = await client.post(
                    "/reports",
                    json={"observation_id": 0},
                )
                assert response.status_code == 400, response.text
                print("PASS: An invalid observation ID returns HTTP 400.")

                # 5. The saved report should appear in the Reports list.
                response = await client.get("/reports")
                assert response.status_code == 200, response.text
                listing = response.json()
                assert listing["total"] == 1
                assert len(listing["reports"]) == 1
                assert listing["reports"][0]["observation_id"] == 101
                print("PASS: The saved report appears in GET /reports.")

                # 6. The report detail endpoint should return the same report.
                response = await client.get("/reports/1")
                assert response.status_code == 200, response.text
                detail = response.json()
                assert detail["observation_id"] == 101
                assert detail["pothole_count"] == 2
                print("PASS: GET /reports/{id} returns the saved report.")

                # 7. Summary should count the report and its potholes.
                response = await client.get("/reports/summary")
                assert response.status_code == 200, response.text
                summary = response.json()
                assert summary["total_reports"] == 1
                assert summary["total_potholes_detected"] == 2
                print("PASS: Reports summary returns correct totals.")

            with db.database_connection() as connection:
                integrity = connection.execute(
                    "PRAGMA integrity_check"
                ).fetchone()[0]
                foreign_keys = connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall()

                assert integrity == "ok", integrity
                assert not foreign_keys, foreign_keys

            print("PASS: Temporary database integrity and foreign keys.")
            print("\nALL REPORT CREATION CHECKS PASSED.")

    finally:
        db.DATABASE_PATH = original_database_path


if __name__ == "__main__":
    asyncio.run(run_tests())

