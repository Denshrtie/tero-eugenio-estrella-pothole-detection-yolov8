
import json
import shutil
import sqlite3
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from backend import backup_service


class RestoreBackupTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.database_path = self.root / "observations.db"
        self.backups_dir = self.root / "backups"
        self.observations_dir = (
            self.root / "backend" / "uploads" / "observations"
        )

        self.observations_dir.mkdir(parents=True)
        self.backups_dir.mkdir(parents=True)

        self.patches = [
            patch.object(
                backup_service,
                "DATABASE_PATH",
                self.database_path,
            ),
            patch.object(
                backup_service,
                "PROJECT_ROOT",
                self.root,
            ),
            patch.object(
                backup_service,
                "BACKEND_DIR",
                self.root / "backend",
            ),
            patch.object(
                backup_service,
                "BACKUPS_DIR",
                self.backups_dir,
            ),
            patch.object(
                backup_service,
                "OBSERVATIONS_DIR",
                self.observations_dir,
            ),
        ]

        for item in self.patches:
            item.start()

        self.create_database()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()

        self.temp.cleanup()

    def create_database(self):
        connection = sqlite3.connect(self.database_path)

        connection.execute(
            """
            CREATE TABLE observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_filename TEXT NOT NULL,
                image_path TEXT NOT NULL,
                source TEXT NOT NULL
                    CHECK (source IN ('camera', 'gallery')),
                observed_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                gps_accuracy REAL,
                location_status TEXT,
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                confidence_threshold REAL NOT NULL,
                pothole_count INTEGER NOT NULL,
                average_confidence REAL,
                detections_json TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observation_id INTEGER NOT NULL UNIQUE,
                saved_at TEXT NOT NULL,
                FOREIGN KEY (observation_id)
                    REFERENCES observations(id)
                    ON DELETE CASCADE
            )
            """
        )

        connection.commit()
        connection.close()

    def observation_record(self, observation_id):
        filename = f"test_{observation_id}.jpg"

        return {
            "id": observation_id,
            "image_filename": filename,
            "image_path": (
                f"backend/uploads/observations/{filename}"
            ),
            "source": "camera",
            "observed_at": "2026-11-09T10:00:00",
            "created_at": "2026-11-09T10:00:00",
            "latitude": 14.7000,
            "longitude": 120.9800,
            "gps_accuracy": 5.0,
            "location_status": "captured",
            "image_width": 640,
            "image_height": 480,
            "confidence_threshold": 0.25,
            "pothole_count": 1,
            "average_confidence": 0.85,
            "detections_json": "[]",
        }

    def report_record(self, report_id, observation_id):
        return {
            "id": report_id,
            "observation_id": observation_id,
            "saved_at": "2026-11-09T10:05:00",
        }

    def insert_observation(self, record):
        columns = backup_service.OBSERVATION_COLUMNS

        connection = sqlite3.connect(self.database_path)

        connection.execute(
            f"""
            INSERT INTO observations ({", ".join(columns)})
            VALUES ({", ".join("?" for _ in columns)})
            """,
            [record[column] for column in columns],
        )

        connection.commit()
        connection.close()

    def insert_report(self, record):
        connection = sqlite3.connect(self.database_path)

        connection.execute(
            """
            INSERT INTO reports (id, observation_id, saved_at)
            VALUES (?, ?, ?)
            """,
            (
                record["id"],
                record["observation_id"],
                record["saved_at"],
            ),
        )

        connection.commit()
        connection.close()

    def create_images(self, record):
        original_path = (
            self.root / record["image_path"]
        )

        annotated_path = original_path.with_name(
            backup_service.get_annotated_filename(
                record["image_filename"]
            )
        )

        original_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        original_path.write_bytes(
            b"temporary-original-image-content"
        )

        annotated_path.write_bytes(
            b"temporary-annotated-image-content"
        )

        return original_path, annotated_path

    def delete_observation_from_test_database(self, observation_id):
        connection = sqlite3.connect(self.database_path)

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            "DELETE FROM observations WHERE id = ?",
            (observation_id,),
        )

        connection.commit()
        connection.close()

    def assert_database_integrity(self):
        connection = sqlite3.connect(self.database_path)

        result = connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        foreign_key_errors = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        connection.close()

        self.assertEqual(result, "ok")
        self.assertEqual(foreign_key_errors, [])

    def test_individual_observation_restore(self):
        observation = self.observation_record(101)
        report = self.report_record(201, 101)

        self.insert_observation(observation)
        self.insert_report(report)

        original_path, annotated_path = self.create_images(
            observation
        )

        backup = backup_service.create_deletion_backup(
            operation="observation",
            target_id=101,
            observation_records=[observation],
            report_records=[report],
        )

        self.delete_observation_from_test_database(101)

        original_path.unlink()
        annotated_path.unlink()

        result = backup_service.restore_deletion_backup(
            backup["backup_id"]
        )

        self.assertEqual(
            result["restored_observations"],
            [101],
        )

        self.assertEqual(
            result["restored_reports"],
            [201],
        )

        self.assertTrue(original_path.is_file())
        self.assertTrue(annotated_path.is_file())

        connection = sqlite3.connect(self.database_path)

        self.assertEqual(
            connection.execute(
                "SELECT COUNT(*) FROM observations WHERE id = 101"
            ).fetchone()[0],
            1,
        )

        self.assertEqual(
            connection.execute(
                "SELECT COUNT(*) FROM reports WHERE id = 201"
            ).fetchone()[0],
            1,
        )

        connection.close()

        self.assert_database_integrity()

    def test_report_restore_does_not_duplicate_observation(self):
        observation = self.observation_record(102)
        report = self.report_record(202, 102)

        self.insert_observation(observation)
        self.insert_report(report)

        backup = backup_service.create_deletion_backup(
            operation="report",
            target_id=202,
            observation_records=[observation],
            report_records=[report],
        )

        connection = sqlite3.connect(self.database_path)

        connection.execute(
            "DELETE FROM reports WHERE id = 202"
        )

        connection.commit()
        connection.close()

        result = backup_service.restore_deletion_backup(
            backup["backup_id"]
        )

        self.assertEqual(
            result["restored_observations"],
            [],
        )

        self.assertEqual(
            result["restored_reports"],
            [202],
        )

        connection = sqlite3.connect(self.database_path)

        self.assertEqual(
            connection.execute(
                "SELECT COUNT(*) FROM observations WHERE id = 102"
            ).fetchone()[0],
            1,
        )

        self.assertEqual(
            connection.execute(
                "SELECT COUNT(*) FROM reports WHERE id = 202"
            ).fetchone()[0],
            1,
        )

        connection.close()

        self.assert_database_integrity()

    def test_bulk_restore_selected_observation(self):
        observations = [
            self.observation_record(103),
            self.observation_record(104),
        ]

        reports = [
            self.report_record(203, 103),
            self.report_record(204, 104),
        ]

        for observation in observations:
            self.insert_observation(observation)
            self.create_images(observation)

        for report in reports:
            self.insert_report(report)

        backup = backup_service.create_deletion_backup(
            operation="all_observations",
            target_id="all",
            observation_records=observations,
            report_records=reports,
        )

        for observation in observations:
            self.delete_observation_from_test_database(
                observation["id"]
            )

            original_path = (
                self.root / observation["image_path"]
            )

            annotated_path = original_path.with_name(
                backup_service.get_annotated_filename(
                    observation["image_filename"]
                )
            )

            original_path.unlink()
            annotated_path.unlink()

        result = backup_service.restore_deletion_backup(
            backup["backup_id"],
            observation_id=103,
        )

        self.assertEqual(
            result["restored_observations"],
            [103],
        )

        self.assertEqual(
            result["restored_reports"],
            [203],
        )

        connection = sqlite3.connect(self.database_path)

        self.assertEqual(
            connection.execute(
                "SELECT COUNT(*) FROM observations"
            ).fetchone()[0],
            1,
        )

        self.assertEqual(
            connection.execute(
                "SELECT COUNT(*) FROM reports"
            ).fetchone()[0],
            1,
        )

        connection.close()

        self.assert_database_integrity()

    def test_bulk_restore_all_observations(self):
        observations = [
            self.observation_record(105),
            self.observation_record(106),
        ]

        reports = [
            self.report_record(205, 105),
            self.report_record(206, 106),
        ]

        for observation in observations:
            self.insert_observation(observation)
            self.create_images(observation)

        for report in reports:
            self.insert_report(report)

        backup = backup_service.create_deletion_backup(
            operation="all_observations",
            target_id="all",
            observation_records=observations,
            report_records=reports,
        )

        for observation in observations:
            self.delete_observation_from_test_database(
                observation["id"]
            )

            original_path = (
                self.root / observation["image_path"]
            )

            annotated_path = original_path.with_name(
                backup_service.get_annotated_filename(
                    observation["image_filename"]
                )
            )

            original_path.unlink()
            annotated_path.unlink()

        result = backup_service.restore_deletion_backup(
            backup["backup_id"]
        )

        self.assertEqual(
            sorted(result["restored_observations"]),
            [105, 106],
        )

        self.assertEqual(
            sorted(result["restored_reports"]),
            [205, 206],
        )

        self.assertEqual(
            result["restored_images"],
            4,
        )

        self.assert_database_integrity()

    def test_duplicate_restore_is_blocked(self):
        observation = self.observation_record(107)
        report = self.report_record(207, 107)

        self.insert_observation(observation)
        self.insert_report(report)

        backup = backup_service.create_deletion_backup(
            operation="observation",
            target_id=107,
            observation_records=[observation],
            report_records=[report],
        )

        self.delete_observation_from_test_database(107)

        backup_service.restore_deletion_backup(
            backup["backup_id"]
        )

        with self.assertRaises(backup_service.BackupError):
            backup_service.restore_deletion_backup(
                backup["backup_id"]
            )

        self.assert_database_integrity()

    def test_missing_images_are_reported(self):
        observation = self.observation_record(108)
        report = self.report_record(208, 108)

        self.insert_observation(observation)
        self.insert_report(report)

        backup = backup_service.create_deletion_backup(
            operation="observation",
            target_id=108,
            observation_records=[observation],
            report_records=[report],
        )

        self.delete_observation_from_test_database(108)

        result = backup_service.restore_deletion_backup(
            backup["backup_id"]
        )

        self.assertEqual(
            result["restored_observations"],
            [108],
        )

        self.assertEqual(
            result["restored_reports"],
            [208],
        )

        self.assertEqual(
            result["restored_images"],
            0,
        )

        self.assertEqual(
            len(result["missing_images"]),
            2,
        )

        self.assert_database_integrity()

    def test_corrupted_backup_image_is_rejected(self):
        observation = self.observation_record(109)
        report = self.report_record(209, 109)

        self.insert_observation(observation)
        self.insert_report(report)
        self.create_images(observation)

        backup = backup_service.create_deletion_backup(
            operation="observation",
            target_id=109,
            observation_records=[observation],
            report_records=[report],
        )

        backup_directory = (
            self.backups_dir / backup["backup_id"]
        )

        manifest_path = backup_directory / "manifest.json"

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        copied_image = (
            backup_directory
            / "images"
            / manifest["images"]["copied_files"][0]["backup_filename"]
        )

        copied_image.write_bytes(
            b"corrupted-image-content"
        )

        with self.assertRaises(backup_service.BackupError):
            backup_service.restore_deletion_backup(
                backup["backup_id"]
            )

        connection = sqlite3.connect(self.database_path)

        self.assertEqual(
            connection.execute(
                "SELECT COUNT(*) FROM observations WHERE id = 109"
            ).fetchone()[0],
            1,
        )

        connection.close()

        self.assert_database_integrity()


if __name__ == "__main__":
    unittest.main(verbosity=2)
