
import asyncio
import json
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx

from backend import backup_service as backups
from backend import database as db
from backend import main as api


TEST_TIMESTAMP = "2026-11-08T12:00:00+00:00"


def print_pass(message):
    print(f"PASS: {message}")


def create_test_observation(
    observation_id: int,
    filename: str,
    image_directory: Path,
):
    """Create one temporary observation and its two temporary image files."""

    relative_path = (
        Path("backend")
        / "uploads"
        / "observations"
        / filename
    ).as_posix()

    original_path = image_directory / filename

    annotated_filename = (
        f"{Path(filename).stem}_annotated{Path(filename).suffix}"
    )
    annotated_path = image_directory / annotated_filename

    original_path.write_bytes(b"temporary original test image")
    annotated_path.write_bytes(b"temporary annotated test image")

    with db.database_connection() as connection:
        connection.execute(
            """
            INSERT INTO observations (
                id,
                image_filename,
                image_path,
                source,
                observed_at,
                created_at,
                latitude,
                longitude,
                gps_accuracy,
                location_status,
                image_width,
                image_height,
                confidence_threshold,
                pothole_count,
                average_confidence,
                detections_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                observation_id,
                filename,
                relative_path,
                "camera",
                TEST_TIMESTAMP,
                TEST_TIMESTAMP,
                None,
                None,
                None,
                "Not recorded",
                100,
                100,
                0.25,
                1,
                0.90,
                json.dumps([]),
            ),
        )

    return original_path, annotated_path


def create_test_report(report_id: int, observation_id: int):
    """Create a temporary report linked to an observation."""

    with db.database_connection() as connection:
        connection.execute(
            """
            INSERT INTO reports (
                id,
                observation_id,
                saved_at
            )
            VALUES (?, ?, ?)
            """,
            (
                report_id,
                observation_id,
                TEST_TIMESTAMP,
            ),
        )


def record_exists(table: str, record_id: int) -> bool:
    """Check whether a temporary database record exists."""

    if table not in {"observations", "reports"}:
        raise ValueError(f"Unsupported table: {table}")

    with db.database_connection() as connection:
        row = connection.execute(
            f"SELECT id FROM {table} WHERE id = ?",
            (record_id,),
        ).fetchone()

    return row is not None


def get_record_count(table: str) -> int:
    """Return the number of rows in an approved test table."""

    if table not in {"observations", "reports"}:
        raise ValueError(f"Unsupported table: {table}")

    with db.database_connection() as connection:
        row = connection.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()

    return row[0]


def get_backup_directory(response: httpx.Response) -> Path:
    """Locate the backup created by a successful deletion request."""

    data = response.json()

    assert data.get("backup_id"), (
        "The deletion response did not include backup_id: "
        f"{data}"
    )

    backup_directory = backups.BACKUPS_DIR / data["backup_id"]

    assert backup_directory.is_dir(), (
        f"Expected backup directory was not created: "
        f"{backup_directory}"
    )

    return backup_directory


def verify_backup_database(
    backup_directory: Path,
    expected_observation_ids=None,
    expected_report_ids=None,
):
    """Verify the SQLite snapshot and its pre-deletion records."""

    database_files = list(backup_directory.rglob("*.db"))

    assert database_files, (
        f"No SQLite database snapshot found in {backup_directory}"
    )

    snapshot_path = database_files[0]

    connection = sqlite3.connect(snapshot_path)

    try:
        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        foreign_keys = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        assert integrity == "ok", integrity
        assert not foreign_keys, foreign_keys

        observation_ids = {
            row[0]
            for row in connection.execute(
                "SELECT id FROM observations"
            ).fetchall()
        }

        report_ids = {
            row[0]
            for row in connection.execute(
                "SELECT id FROM reports"
            ).fetchall()
        }

        if expected_observation_ids is not None:
            assert expected_observation_ids.issubset(
                observation_ids
            ), (
                "The backup snapshot is missing expected observations. "
                f"Expected: {expected_observation_ids}; "
                f"Found: {observation_ids}"
            )

        if expected_report_ids is not None:
            assert expected_report_ids.issubset(
                report_ids
            ), (
                "The backup snapshot is missing expected reports. "
                f"Expected: {expected_report_ids}; "
                f"Found: {report_ids}"
            )

    finally:
        connection.close()

    return snapshot_path



def verify_image_backups(
    backup_directory: Path,
    expected_image_count: int,
):
    """Verify copied images using the actual backup manifest structure."""

    manifest_path = backup_directory / "manifest.json"

    assert manifest_path.is_file(), (
        f"Backup manifest is missing: {manifest_path}"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    images_information = manifest.get("images", {})

    copied_images = images_information.get("copied_files", [])
    missing_images = images_information.get("missing_files", [])

    assert isinstance(copied_images, list), (
        "Manifest images.copied_files must be a list."
    )

    assert isinstance(missing_images, list), (
        "Manifest images.missing_files must be a list."
    )

    assert len(copied_images) == expected_image_count, (
        "Unexpected number of copied images. "
        f"Expected: {expected_image_count}; "
        f"Found: {len(copied_images)}"
    )

    for image_entry in copied_images:
        assert image_entry.get("verified") is True, (
            f"Image was not marked as verified: {image_entry}"
        )

        backup_filename = image_entry.get("backup_filename")

        assert backup_filename, (
            f"Image entry has no backup_filename: {image_entry}"
        )

        # Ensure the manifest filename cannot escape the images folder.
        assert Path(backup_filename).name == backup_filename, (
            f"Unsafe backup filename: {backup_filename}"
        )

        copied_file = (
            backup_directory / "images" / backup_filename
        )

        assert copied_file.is_file(), (
            f"Backed-up image is missing: {copied_file}"
        )

        assert copied_file.stat().st_size == image_entry.get("size_bytes"), (
            f"Image size does not match manifest: {backup_filename}"
        )

        assert backups.calculate_sha256(copied_file) == image_entry.get("sha256"), (
            f"Image checksum does not match manifest: {backup_filename}"
        )

    verification = manifest.get("verification", {})

    assert verification.get("copied_images_verified") is True, (
        "Manifest does not confirm copied-image verification."
    )

    assert verification.get("missing_images_recorded") is True, (
        "Manifest does not confirm missing-image recording."
    )

    return manifest


async def run_tests():
    """Run all deletion endpoint tests using isolated temporary storage."""

    # Save the real project configuration so it can be restored afterward.
    original_db_path = db.DATABASE_PATH

    original_api_project_root = api.PROJECT_ROOT
    original_api_observations_dir = api.OBSERVATIONS_DIR

    original_backup_db_path = backups.DATABASE_PATH
    original_backup_project_root = backups.PROJECT_ROOT
    original_backup_observations_dir = backups.OBSERVATIONS_DIR
    original_backup_directory = backups.BACKUPS_DIR

    original_create_deletion_backup = api.create_deletion_backup

    try:
        with tempfile.TemporaryDirectory(
            prefix="pothole_deletion_tests_"
        ) as temporary_directory:

            temporary_root = Path(temporary_directory)

            # All test operations are redirected to this temporary project.
            test_project = temporary_root / "project"
            test_data = temporary_root / "data"

            test_images = (
                test_project
                / "backend"
                / "uploads"
                / "observations"
            )

            test_backups = (
                test_project
                / "backend"
                / "backups"
                / "deletion_backups"
            )

            test_data.mkdir(parents=True)
            test_images.mkdir(parents=True)
            test_backups.mkdir(parents=True)

            test_database = test_data / "test_observations.db"

            # Redirect BOTH database modules to the temporary database.
            db.DATABASE_PATH = test_database
            backups.DATABASE_PATH = test_database

            # Redirect the API image operations.
            api.PROJECT_ROOT = test_project
            api.OBSERVATIONS_DIR = test_images

            # Redirect the backup service image and backup operations.
            backups.PROJECT_ROOT = test_project
            backups.OBSERVATIONS_DIR = test_images
            backups.BACKUPS_DIR = test_backups

            # Initialize only the temporary database.
            db.initialize_database()

            transport = httpx.ASGITransport(app=api.app)

            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://test",
            ) as client:

                # -----------------------------------------------------
                # TEST 1: REPORT DELETION
                # -----------------------------------------------------

                print("\nTEST 1: Report deletion")

                report_original, report_annotated = (
                    create_test_observation(
                        101,
                        "report_test.jpg",
                        test_images,
                    )
                )

                create_test_report(201, 101)

                response = await client.delete("/reports/201")

                assert response.status_code == 200, response.text

                assert not record_exists("reports", 201)
                assert record_exists("observations", 101)

                assert report_original.is_file()
                assert report_annotated.is_file()

                report_backup = get_backup_directory(response)

                verify_backup_database(
                    report_backup,
                    expected_observation_ids={101},
                    expected_report_ids={201},
                )

                verify_image_backups(
                    report_backup,
                    expected_image_count=2,
                )

                print_pass(
                    "Report deletion creates a verified backup."
                )
                print_pass(
                    "Report deletion preserves its History observation."
                )
                print_pass(
                    "Report deletion preserves the original and "
                    "annotated images."
                )

                # -----------------------------------------------------
                # TEST 2: INDIVIDUAL OBSERVATION DELETION
                # -----------------------------------------------------

                print("\nTEST 2: Individual observation deletion")

                observation_original, observation_annotated = (
                    create_test_observation(
                        102,
                        "observation_test.jpg",
                        test_images,
                    )
                )

                create_test_report(202, 102)

                response = await client.delete(
                    "/observations/102"
                )

                assert response.status_code == 200, response.text

                assert not record_exists("observations", 102)
                assert not record_exists("reports", 202)

                assert not observation_original.exists()
                assert not observation_annotated.exists()

                observation_backup = get_backup_directory(response)

                verify_backup_database(
                    observation_backup,
                    expected_observation_ids={102},
                    expected_report_ids={202},
                )

                verify_image_backups(
                    observation_backup,
                    expected_image_count=2,
                )

                print_pass(
                    "Individual observation deletion creates a "
                    "verified backup."
                )
                print_pass(
                    "The backup contains the observation and its "
                    "linked report."
                )
                print_pass(
                    "Individual deletion removes the observation, "
                    "linked report, and image files."
                )

                # -----------------------------------------------------
                # TEST 3: BULK OBSERVATION DELETION
                # -----------------------------------------------------

                print("\nTEST 3: Bulk observation deletion")

                bulk_original_1, bulk_annotated_1 = (
                    create_test_observation(
                        103,
                        "bulk_test_1.jpg",
                        test_images,
                    )
                )

                bulk_original_2, bulk_annotated_2 = (
                    create_test_observation(
                        104,
                        "bulk_test_2.jpg",
                        test_images,
                    )
                )

                create_test_report(203, 103)

                response = await client.delete("/observations")

                assert response.status_code == 200, response.text

                assert get_record_count("observations") == 0
                assert get_record_count("reports") == 0

                assert not bulk_original_1.exists()
                assert not bulk_annotated_1.exists()
                assert not bulk_original_2.exists()
                assert not bulk_annotated_2.exists()

                bulk_backup = get_backup_directory(response)

                verify_backup_database(
                    bulk_backup,
                    expected_observation_ids={103, 104},
                    expected_report_ids={203},
                )

                verify_image_backups(
                    bulk_backup,
                    expected_image_count=6,
                )

                print_pass(
                    "Bulk deletion creates a verified backup."
                )
                print_pass(
                    "The backup contains all affected observations "
                    "and linked reports."
                )
                print_pass(
                    "Bulk deletion removes all observations, reports, "
                    "and their image files."
                )

                # -----------------------------------------------------
                # TEST 4: NONEXISTENT RECORDS
                # -----------------------------------------------------

                print("\nTEST 4: Nonexistent records")

                response = await client.delete(
                    "/reports/999999"
                )

                assert response.status_code == 404, response.text

                response = await client.delete(
                    "/observations/999999"
                )

                assert response.status_code == 404, response.text

                print_pass(
                    "Deleting nonexistent reports returns HTTP 404."
                )
                print_pass(
                    "Deleting nonexistent observations returns HTTP 404."
                )

                # -----------------------------------------------------
                # TEST 5: BACKUP FAILURE MUST BLOCK DELETION
                # -----------------------------------------------------

                print("\nTEST 5: Backup failure protection")

                failure_original, failure_annotated = (
                    create_test_observation(
                        105,
                        "backup_failure_test.jpg",
                        test_images,
                    )
                )

                create_test_report(205, 105)

                def simulate_backup_failure(**kwargs):
                    raise backups.BackupError(
                        "Simulated backup failure for regression test."
                    )

                # Replace only the API's imported backup function.
                # The temporary database and files remain available.
                with patch.object(
                    api,
                    "create_deletion_backup",
                    side_effect=simulate_backup_failure,
                ):

                    # Report deletion must be blocked.
                    response = await client.delete("/reports/205")

                    assert response.status_code == 500, response.text

                    assert record_exists("reports", 205)
                    assert record_exists("observations", 105)

                    assert failure_original.is_file()
                    assert failure_annotated.is_file()

                    print_pass(
                        "Report deletion is blocked when backup creation fails."
                    )

                    # Individual observation deletion must be blocked.
                    response = await client.delete(
                        "/observations/105"
                    )

                    assert response.status_code == 500, response.text

                    assert record_exists("observations", 105)
                    assert record_exists("reports", 205)

                    assert failure_original.is_file()
                    assert failure_annotated.is_file()

                    print_pass(
                        "Individual observation deletion is blocked "
                        "when backup creation fails."
                    )

                    # Bulk deletion must also be blocked.
                    response = await client.delete("/observations")

                    assert response.status_code == 500, response.text

                    assert record_exists("observations", 105)
                    assert record_exists("reports", 205)

                    assert failure_original.is_file()
                    assert failure_annotated.is_file()

                    print_pass(
                        "Bulk observation deletion is blocked "
                        "when backup creation fails."
                    )

                # -----------------------------------------------------
                # TEST 6: FINAL DATABASE INTEGRITY
                # -----------------------------------------------------

                print("\nTEST 6: Database integrity")

                with db.database_connection() as connection:
                    integrity = connection.execute(
                        "PRAGMA integrity_check"
                    ).fetchone()[0]

                    foreign_keys = connection.execute(
                        "PRAGMA foreign_key_check"
                    ).fetchall()

                assert integrity == "ok", integrity
                assert not foreign_keys, foreign_keys

                print_pass(
                    "Temporary database integrity and foreign keys."
                )

                print("\nALL BACKEND DELETION REGRESSION TESTS PASSED.")

    finally:
        # Restore all real project configuration, even if a test fails.
        db.DATABASE_PATH = original_db_path

        api.PROJECT_ROOT = original_api_project_root
        api.OBSERVATIONS_DIR = original_api_observations_dir

        backups.DATABASE_PATH = original_backup_db_path
        backups.PROJECT_ROOT = original_backup_project_root
        backups.OBSERVATIONS_DIR = original_backup_observations_dir
        backups.BACKUPS_DIR = original_backup_directory

        api.create_deletion_backup = original_create_deletion_backup

        print("\nTemporary test configuration restored.")


if __name__ == "__main__":
    asyncio.run(run_tests())
