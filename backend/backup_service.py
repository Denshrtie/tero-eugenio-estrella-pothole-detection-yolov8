
import hashlib
import json
import shutil
import sqlite3
import uuid

from datetime import datetime, timezone
from pathlib import Path

from backend.database import DATABASE_PATH


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent

BACKUPS_DIR = BACKEND_DIR / "backups" / "deletion_backups"
OBSERVATIONS_DIR = BACKEND_DIR / "uploads" / "observations"

OBSERVATION_COLUMNS = (
    "id",
    "image_filename",
    "image_path",
    "source",
    "observed_at",
    "created_at",
    "latitude",
    "longitude",
    "gps_accuracy",
    "location_status",
    "image_width",
    "image_height",
    "confidence_threshold",
    "pothole_count",
    "average_confidence",
    "detections_json",
)

REPORT_COLUMNS = (
    "id",
    "observation_id",
    "saved_at",
)

SUPPORTED_OPERATIONS = {
    "report",
    "observation",
    "all_observations",
}


# --------------------------------------------------
# Exceptions
# --------------------------------------------------

class BackupError(Exception):
    """Raised when a backup or restore cannot be safely completed."""


# --------------------------------------------------
# General helpers
# --------------------------------------------------

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def row_to_dict(row):
    """Convert a SQLite row or dictionary into a regular dictionary."""

    if row is None:
        return {}

    if isinstance(row, dict):
        return dict(row)

    try:
        return dict(row)
    except (TypeError, ValueError) as exc:
        raise BackupError(
            "A database record could not be converted into a dictionary."
        ) from exc


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def is_path_inside_directory(path: Path, directory: Path) -> bool:
    """Check whether a resolved path is inside a resolved directory."""

    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except (ValueError, OSError):
        return False


def _safe_backup_directory(backup_id: str) -> Path:
    """Resolve a backup ID without permitting path traversal."""

    if (
        not isinstance(backup_id, str)
        or not backup_id
        or backup_id in {".", ".."}
        or Path(backup_id).name != backup_id
        or "/" in backup_id
        or "\\" in backup_id
    ):
        raise BackupError("Invalid backup identifier.")

    directory = (BACKUPS_DIR / backup_id).resolve()

    if not is_path_inside_directory(directory, BACKUPS_DIR):
        raise BackupError(
            "Backup path is outside the approved backup directory."
        )

    if not directory.is_dir():
        raise BackupError(f"Backup does not exist: {backup_id}")

    return directory


# --------------------------------------------------
# Database verification
# --------------------------------------------------

def verify_database_snapshot(database_path: Path):
    """Verify that a SQLite backup is readable and structurally valid."""

    if not database_path.is_file():
        raise BackupError(
            "Database backup file was not created."
        )

    connection = None

    try:
        connection = sqlite3.connect(
            str(database_path),
            timeout=10,
        )

        integrity_result = connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()

        if not integrity_result or integrity_result[0] != "ok":
            raise BackupError(
                f"Database integrity check failed: {integrity_result}"
            )

        foreign_key_errors = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if foreign_key_errors:
            raise BackupError(
                "Database backup contains foreign-key violations."
            )

    except sqlite3.Error as exc:
        raise BackupError(
            f"Could not verify database backup: {exc}"
        ) from exc

    finally:
        if connection is not None:
            connection.close()


# --------------------------------------------------
# Database backup
# --------------------------------------------------

def create_database_snapshot(destination_path: Path):
    """
    Create a consistent SQLite database snapshot.

    The source database is not modified.
    """

    if not DATABASE_PATH.is_file():
        raise BackupError(
            f"Active database does not exist: {DATABASE_PATH}"
        )

    source = None
    destination = None

    try:
        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        source = sqlite3.connect(
            str(DATABASE_PATH),
            timeout=10,
        )

        destination = sqlite3.connect(
            str(destination_path),
            timeout=10,
        )

        source.backup(destination)
        destination.commit()

    except (sqlite3.Error, OSError) as exc:
        raise BackupError(
            f"SQLite database backup failed: {exc}"
        ) from exc

    finally:
        if destination is not None:
            destination.close()

        if source is not None:
            source.close()

    verify_database_snapshot(destination_path)

    try:
        return {
            "filename": destination_path.name,
            "size_bytes": destination_path.stat().st_size,
            "sha256": calculate_sha256(destination_path),
            "integrity_check": "ok",
            "foreign_key_check": "passed",
        }

    except OSError as exc:
        raise BackupError(
            f"Could not calculate database backup information: {exc}"
        ) from exc


# --------------------------------------------------
# Image path validation
# --------------------------------------------------

def get_safe_image_path(relative_path: str) -> Path:
    """
    Resolve an image path while restricting access to the
    observations image directory.
    """

    if not isinstance(relative_path, str) or not relative_path.strip():
        raise BackupError(
            "An observation contains an invalid image path."
        )

    image_path = (
        PROJECT_ROOT / relative_path
    ).resolve()

    allowed_directory = OBSERVATIONS_DIR.resolve()

    try:
        image_path.relative_to(allowed_directory)

    except ValueError as exc:
        raise BackupError(
            "An observation image path points outside the "
            "approved observations directory."
        ) from exc

    return image_path


def get_annotated_filename(original_filename: str) -> str:
    """Generate the expected annotated image filename."""

    original_path = Path(original_filename)

    return (
        f"{original_path.stem}_annotated"
        f"{original_path.suffix}"
    )


def validate_observation_image_information(observation: dict):
    """
    Validate the image filename and path stored in an observation.
    """

    observation_id = observation.get("id")

    image_filename = observation.get("image_filename")
    image_path_value = observation.get("image_path")

    if not isinstance(image_filename, str) or not image_filename.strip():
        raise BackupError(
            f"Observation #{observation_id} has an invalid image filename."
        )

    if not isinstance(image_path_value, str) or not image_path_value.strip():
        raise BackupError(
            f"Observation #{observation_id} has an invalid image path."
        )

    filename_path = Path(image_filename)

    if (
        filename_path.name != image_filename
        or filename_path.name in {"", ".", ".."}
    ):
        raise BackupError(
            f"Observation #{observation_id} contains an unsafe image filename."
        )

    stored_path_filename = Path(image_path_value).name

    if stored_path_filename != image_filename:
        raise BackupError(
            f"Observation #{observation_id} has inconsistent image filename "
            "and image path information."
        )

    return image_filename, image_path_value


# --------------------------------------------------
# Image backup
# --------------------------------------------------

def backup_observation_images(
    staging_directory: Path,
    observation_records: list,
):
    """
    Copy available original and annotated images.

    Missing images are recorded in the manifest.
    Failed copies and checksum mismatches abort the backup.
    """

    images_directory = staging_directory / "images"

    try:
        images_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    except OSError as exc:
        raise BackupError(
            f"Could not create the backup images directory: {exc}"
        ) from exc

    copied_files = []
    missing_files = []

    for observation_record in observation_records:

        observation = row_to_dict(observation_record)

        observation_id = observation.get("id")

        image_filename, image_path_value = (
            validate_observation_image_information(observation)
        )

        original_path = get_safe_image_path(
            image_path_value
        )

        annotated_filename = get_annotated_filename(
            image_filename
        )

        annotated_relative_path = (
            Path(image_path_value).parent
            / annotated_filename
        )

        annotated_path = get_safe_image_path(
            str(annotated_relative_path)
        )

        image_candidates = [
            ("original", original_path),
            ("annotated", annotated_path),
        ]

        for image_type, source_path in image_candidates:

            if not source_path.is_file():
                missing_files.append({
                    "observation_id": observation_id,
                    "image_type": image_type,
                    "filename": source_path.name,
                    "reason": "File does not exist.",
                })

                continue

            destination_filename = (
                f"observation_{observation_id}_"
                f"{image_type}_{source_path.name}"
            )

            destination_path = (
                images_directory / destination_filename
            )

            try:
                shutil.copy2(
                    source_path,
                    destination_path,
                )

                source_hash = calculate_sha256(source_path)

                destination_hash = calculate_sha256(
                    destination_path
                )

                if source_hash != destination_hash:
                    raise BackupError(
                        f"Image verification failed: {source_path.name}"
                    )

                copied_files.append({
                    "observation_id": observation_id,
                    "image_type": image_type,
                    "original_filename": source_path.name,
                    "backup_filename": destination_filename,
                    "size_bytes": destination_path.stat().st_size,
                    "sha256": destination_hash,
                    "verified": True,
                })

            except BackupError:
                raise

            except OSError as exc:
                raise BackupError(
                    f"Could not copy image {source_path.name}: {exc}"
                ) from exc

    return {
        "copied_files": copied_files,
        "missing_files": missing_files,
    }


# --------------------------------------------------
# Manifest creation and verification
# --------------------------------------------------

def create_manifest(
    backup_id: str,
    operation: str,
    target_id,
    database_information: dict,
    image_information: dict,
    observation_records: list,
    report_records: list,
):
    """Build the JSON manifest describing the backup."""

    return {
        "backup_id": backup_id,
        "backup_type": "deletion_backup",
        "operation": operation,
        "target_id": target_id,
        "created_at": utc_now(),
        "status": "verified",
        "database": database_information,
        "images": image_information,
        "records": {
            "observations": [
                row_to_dict(row)
                for row in observation_records
            ],
            "reports": [
                row_to_dict(row)
                for row in report_records
            ],
        },
        "verification": {
            "database_verified": True,
            "copied_images_verified": all(
                item["verified"]
                for item in image_information["copied_files"]
            ),
            "missing_images_recorded": True,
        },
    }


def verify_manifest(
    manifest_path: Path,
    staging_directory: Path,
    expected_backup_id: str,
):
    """Verify the manifest and all files it describes."""

    if not manifest_path.is_file():
        raise BackupError(
            "Backup manifest was not created."
        )

    try:
        with manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            manifest = json.load(file)

    except (OSError, json.JSONDecodeError) as exc:
        raise BackupError(
            f"Could not read the backup manifest: {exc}"
        ) from exc

    if not isinstance(manifest, dict):
        raise BackupError(
            "Backup manifest must contain a JSON object."
        )

    if manifest.get("backup_id") != expected_backup_id:
        raise BackupError(
            "Backup manifest identifier does not match."
        )

    if manifest.get("backup_type") != "deletion_backup":
        raise BackupError(
            "Invalid backup type in manifest."
        )

    if manifest.get("status") != "verified":
        raise BackupError(
            "Backup manifest is not marked as verified."
        )

    if manifest.get("operation") not in SUPPORTED_OPERATIONS:
        raise BackupError(
            "Manifest contains an unsupported backup operation."
        )

    database_information = manifest.get("database")
    images_information = manifest.get("images")
    verification_information = manifest.get("verification")
    records = manifest.get("records")

    if not all(isinstance(item, dict) for item in (
        database_information,
        images_information,
        verification_information,
        records,
    )):
        raise BackupError(
            "Manifest contains invalid sections."
        )

    database_filename = database_information.get("filename")

    if (
        not isinstance(database_filename, str)
        or Path(database_filename).name != database_filename
        or database_filename != "observations.db"
    ):
        raise BackupError(
            "Manifest contains an unsafe database filename."
        )

    database_path = (
        staging_directory / database_filename
    )

    if not database_path.is_file():
        raise BackupError(
            "The database file described in the manifest is missing."
        )

    verify_database_snapshot(database_path)

    if calculate_sha256(database_path) != database_information.get("sha256"):
        raise BackupError(
            "Database snapshot checksum verification failed."
        )

    if database_information.get("size_bytes") != database_path.stat().st_size:
        raise BackupError(
            "Database snapshot size verification failed."
        )

    if verification_information.get("database_verified") is not True:
        raise BackupError(
            "Database verification was not recorded in the manifest."
        )

    copied_files = images_information.get("copied_files")
    missing_files = images_information.get("missing_files")

    if not isinstance(copied_files, list):
        raise BackupError(
            "Manifest contains an invalid copied-images list."
        )

    if not isinstance(missing_files, list):
        raise BackupError(
            "Manifest contains an invalid missing-images list."
        )

    for image in copied_files:

        if not isinstance(image, dict):
            raise BackupError(
                "Manifest contains an invalid image entry."
            )

        backup_filename = image.get("backup_filename")
        expected_hash = image.get("sha256")

        if (
            not isinstance(backup_filename, str)
            or not backup_filename
            or Path(backup_filename).name != backup_filename
        ):
            raise BackupError(
                "Manifest contains an invalid backup image filename."
            )

        copied_path = (
            staging_directory
            / "images"
            / backup_filename
        )

        if not is_path_inside_directory(
            copied_path,
            staging_directory / "images",
        ):
            raise BackupError(
                "A backup image path is outside the images directory."
            )

        if not copied_path.is_file():
            raise BackupError(
                f"A copied image is missing: {backup_filename}"
            )

        if calculate_sha256(copied_path) != expected_hash:
            raise BackupError(
                f"Image checksum verification failed: {backup_filename}"
            )

        if image.get("size_bytes") != copied_path.stat().st_size:
            raise BackupError(
                f"Image size verification failed: {backup_filename}"
            )

        if image.get("verified") is not True:
            raise BackupError(
                f"Image is not marked as verified: {backup_filename}"
            )

    for missing in missing_files:
        if not isinstance(missing, dict):
            raise BackupError(
                "Manifest contains an invalid missing-image entry."
            )

    if verification_information.get("copied_images_verified") is not True:
        raise BackupError(
            "Copied-image verification was not recorded."
        )

    if verification_information.get("missing_images_recorded") is not True:
        raise BackupError(
            "Missing-image handling was not recorded."
        )

    if not isinstance(records.get("observations"), list):
        raise BackupError(
            "Manifest contains an invalid observations record list."
        )

    if not isinstance(records.get("reports"), list):
        raise BackupError(
            "Manifest contains an invalid reports record list."
        )

    return manifest


# --------------------------------------------------
# Main backup function
# --------------------------------------------------

def create_deletion_backup(
    operation: str,
    target_id=None,
    observation_records=None,
    report_records=None,
):
    """
    Create and verify a complete backup before a deletion.

    Supported operations:
        report
        observation
        all_observations

    This function does not delete database records or images.
    """

    if operation not in SUPPORTED_OPERATIONS:
        raise BackupError(
            f"Unsupported backup operation: {operation}"
        )

    observation_records = list(
        observation_records or []
    )

    report_records = list(
        report_records or []
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    unique_suffix = uuid.uuid4().hex[:8]

    target_label = (
        str(target_id)
        if target_id is not None
        else "all"
    )

    if (
        Path(target_label).name != target_label
        or "/" in target_label
        or "\\" in target_label
    ):
        raise BackupError(
            "Invalid backup target identifier."
        )

    backup_id = (
        f"{operation}_{target_label}_"
        f"{timestamp}_{unique_suffix}"
    )

    staging_directory = None

    try:
        BACKUPS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        staging_directory = (
            BACKUPS_DIR / f".{backup_id}.incomplete"
        )

        final_directory = BACKUPS_DIR / backup_id

        if staging_directory.exists() or final_directory.exists():
            raise BackupError(
                "A backup directory with this identifier already exists."
            )

        staging_directory.mkdir(
            parents=True,
            exist_ok=False,
        )

        database_information = create_database_snapshot(
            staging_directory / "observations.db"
        )

        image_information = backup_observation_images(
            staging_directory,
            observation_records,
        )

        manifest = create_manifest(
            backup_id=backup_id,
            operation=operation,
            target_id=target_id,
            database_information=database_information,
            image_information=image_information,
            observation_records=observation_records,
            report_records=report_records,
        )

        manifest_path = staging_directory / "manifest.json"

        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=4,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )

        verify_manifest(
            manifest_path=manifest_path,
            staging_directory=staging_directory,
            expected_backup_id=backup_id,
        )

        staging_directory.rename(final_directory)

        print(
            f"Deletion backup created and verified: {backup_id}"
        )

        return {
            "success": True,
            "backup_id": backup_id,
            "backup_path": (
                str(final_directory.relative_to(PROJECT_ROOT))
                if final_directory.is_relative_to(PROJECT_ROOT)
                else str(final_directory)
            ),
            "database_verified": True,
            "copied_images": len(
                image_information["copied_files"]
            ),
            "missing_images": len(
                image_information["missing_files"]
            ),
        }

    except BackupError as exc:
        cleanup_warning = None

        if staging_directory is not None and staging_directory.exists():
            try:
                shutil.rmtree(staging_directory)
            except OSError as cleanup_error:
                cleanup_warning = (
                    f" Incomplete backup cleanup also failed: "
                    f"{cleanup_error}"
                )

        raise BackupError(
            f"{exc}{cleanup_warning or ''}"
        ) from exc

    except Exception as exc:
        cleanup_warning = None

        if staging_directory is not None and staging_directory.exists():
            try:
                shutil.rmtree(staging_directory)
            except OSError as cleanup_error:
                cleanup_warning = (
                    f" Incomplete backup cleanup also failed: "
                    f"{cleanup_error}"
                )

        raise BackupError(
            f"Deletion backup could not be completed: "
            f"{exc}{cleanup_warning or ''}"
        ) from exc


# --------------------------------------------------
# Backup listing and retrieval
# --------------------------------------------------

def get_deletion_backup(backup_id: str):
    """Load and fully verify one backup before exposing its manifest."""

    backup_directory = _safe_backup_directory(backup_id)

    manifest = verify_manifest(
        backup_directory / "manifest.json",
        backup_directory,
        backup_id,
    )

    return {
        "backup_id": backup_id,
        "backup_path": str(backup_directory),
        "manifest": manifest,
    }


def list_deletion_backups():
    """Return verified deletion backups, newest first."""

    if not BACKUPS_DIR.exists():
        return []

    results = []

    for directory in BACKUPS_DIR.iterdir():

        if not directory.is_dir() or directory.name.startswith("."):
            continue

        try:
            backup = get_deletion_backup(directory.name)
            manifest = backup["manifest"]

            results.append({
                "backup_id": manifest["backup_id"],
                "operation": manifest["operation"],
                "target_id": manifest.get("target_id"),
                "created_at": manifest.get("created_at"),
                "status": "verified",
                "observation_count": len(
                    manifest["records"]["observations"]
                ),
                "report_count": len(
                    manifest["records"]["reports"]
                ),
                "copied_images": len(
                    manifest["images"]["copied_files"]
                ),
                "missing_images": len(
                    manifest["images"]["missing_files"]
                ),
            })

        except (BackupError, OSError, ValueError, TypeError):
            continue

    return sorted(
        results,
        key=lambda item: item.get("created_at") or "",
        reverse=True,
    )


# --------------------------------------------------
# Restore validation helpers
# --------------------------------------------------

def _validate_record(record: dict, columns: tuple, label: str):
    """Validate a record against a fixed database column list."""

    if not isinstance(record, dict):
        raise BackupError(
            f"Backup contains an invalid {label} record."
        )

    missing = [
        column for column in columns
        if column not in record
    ]

    if missing:
        raise BackupError(
            f"Backup {label} record is missing required fields: {missing}"
        )

    if any(key not in columns for key in record):
        raise BackupError(
            f"Backup {label} record contains unexpected fields."
        )

    return {
        column: record[column]
        for column in columns
    }


def _validate_manifest_records(manifest: dict):
    """Validate all backed-up observation and report records."""

    records = manifest.get("records")

    if not isinstance(records, dict):
        raise BackupError(
            "Backup manifest has no valid records section."
        )

    observations = records.get("observations")
    reports = records.get("reports")

    if not isinstance(observations, list) or not isinstance(reports, list):
        raise BackupError(
            "Backup manifest contains invalid record lists."
        )

    validated_observations = [
        _validate_record(row, OBSERVATION_COLUMNS, "observation")
        for row in observations
    ]

    validated_reports = [
        _validate_record(row, REPORT_COLUMNS, "report")
        for row in reports
    ]

    observation_ids = [
        row["id"] for row in validated_observations
    ]

    report_ids = [
        row["id"] for row in validated_reports
    ]

    if len(observation_ids) != len(set(observation_ids)):
        raise BackupError(
            "Backup contains duplicate observation IDs."
        )

    if len(report_ids) != len(set(report_ids)):
        raise BackupError(
            "Backup contains duplicate report IDs."
        )

    known_observation_ids = set(observation_ids)

    for report in validated_reports:

        if report["observation_id"] not in known_observation_ids:
            raise BackupError(
                "A backed-up report references an observation not included "
                "in the backup."
            )

    return validated_observations, validated_reports


# --------------------------------------------------
# Restore image staging
# --------------------------------------------------

def _prepare_restore_images(
    backup_directory: Path,
    manifest: dict,
    observations: list,
):
    """
    Stage image copies in the active observations directory.

    Existing destination files are never overwritten.
    Temporary copies are removed if restoration fails.
    """

    observation_by_id = {
        row["id"]: row
        for row in observations
    }

    copied_entries = manifest["images"]["copied_files"]

    staged = []
    reserved_destinations = set()

    try:
        OBSERVATIONS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        for entry in copied_entries:

            observation_id = entry.get("observation_id")

            if observation_id not in observation_by_id:
                continue

            image_type = entry.get("image_type")

            if image_type not in {"original", "annotated"}:
                raise BackupError(
                    "Backup contains an unsupported image type."
                )

            observation = observation_by_id[observation_id]

            image_filename, image_path_value = (
                validate_observation_image_information(observation)
            )

            expected_filename = (
                image_filename
                if image_type == "original"
                else get_annotated_filename(image_filename)
            )

            if entry.get("original_filename") != expected_filename:
                raise BackupError(
                    "Backup image filename does not match its observation."
                )

            backup_filename = entry.get("backup_filename")

            if (
                not isinstance(backup_filename, str)
                or not backup_filename
                or Path(backup_filename).name != backup_filename
            ):
                raise BackupError(
                    "Backup contains an unsafe image filename."
                )

            source_path = (
                backup_directory / "images" / backup_filename
            ).resolve()

            if not is_path_inside_directory(
                source_path,
                backup_directory / "images",
            ):
                raise BackupError(
                    "Backup image path is outside its images folder."
                )

            if not source_path.is_file():
                raise BackupError(
                    f"Backup image is missing: {backup_filename}"
                )

            if calculate_sha256(source_path) != entry.get("sha256"):
                raise BackupError(
                    f"Backup image checksum mismatch: {backup_filename}"
                )

            if source_path.stat().st_size != entry.get("size_bytes"):
                raise BackupError(
                    f"Backup image size mismatch: {backup_filename}"
                )

            if image_type == "original":

                destination_path = get_safe_image_path(
                    image_path_value
                )

            else:

                annotated_relative_path = (
                    Path(image_path_value).parent
                    / get_annotated_filename(image_filename)
                )

                destination_path = get_safe_image_path(
                    str(annotated_relative_path)
                )

            destination_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            destination_key = str(
                destination_path.resolve()
            ).casefold()

            if destination_key in reserved_destinations:
                raise BackupError(
                    "Multiple backup images target the same file."
                )

            reserved_destinations.add(destination_key)

            if destination_path.exists():
                raise BackupError(
                    f"Restore would overwrite an existing image: "
                    f"{destination_path.name}"
                )

            temporary_path = destination_path.with_name(
                f".{destination_path.name}.restore_{uuid.uuid4().hex}.tmp"
            )

            # Register the temporary path before copying so that a failed
            # copy or checksum check can still be cleaned up.
            staged_item = {
                "temporary_path": temporary_path,
                "destination_path": destination_path,
                "observation_id": observation_id,
                "image_type": image_type,
            }

            staged.append(staged_item)

            shutil.copy2(
                source_path,
                temporary_path,
            )

            if calculate_sha256(temporary_path) != entry.get("sha256"):
                raise BackupError(
                    f"Restored image verification failed: "
                    f"{destination_path.name}"
                )

        return staged

    except Exception:

        for item in staged:
            try:
                item["temporary_path"].unlink(missing_ok=True)
            except OSError:
                pass

        raise


# --------------------------------------------------
# Database record insertion
# --------------------------------------------------

def _insert_record(
    connection,
    table_name: str,
    record: dict,
    columns: tuple,
):
    """Insert a validated record using fixed internal table and column names."""

    column_sql = ", ".join(columns)
    placeholders = ", ".join("?" for _ in columns)

    values = [
        record[column]
        for column in columns
    ]

    connection.execute(
        f"INSERT INTO {table_name} ({column_sql}) VALUES ({placeholders})",
        values,
    )


# --------------------------------------------------
# Restore operation
# --------------------------------------------------

def restore_deletion_backup(
    backup_id: str,
    observation_id=None,
):
    """
    Restore records from a verified deletion backup.

    REPORT BACKUP:
        Restores the report only.
        Its History observation must still exist.

    INDIVIDUAL OBSERVATION BACKUP:
        Restores the observation and its associated report(s).

    BULK OBSERVATION BACKUP:
        Restores all observations and reports if observation_id is omitted.
        Restores only the selected observation and its associated report(s)
        if observation_id is supplied.

    Original IDs and relationships are preserved.

    Existing records and images are never overwritten.
    The active database is never replaced by a backup snapshot.
    """

    backup = get_deletion_backup(backup_id)

    backup_directory = Path(
        backup["backup_path"]
    )

    manifest = backup["manifest"]

    observations, reports = _validate_manifest_records(
        manifest
    )

    operation = manifest["operation"]

    selected_observations = observations
    selected_reports = reports

    # --------------------------------------------------
    # Determine which records to restore
    # --------------------------------------------------

    if operation == "report":

        if observation_id is not None:
            raise BackupError(
                "A report backup is restored as a report, "
                "not by observation ID."
            )

        if len(reports) != 1:
            raise BackupError(
                "A report backup must contain exactly one report."
            )

        # The observation was not deleted by a report deletion.
        # Do not restore it or create a duplicate History entry.
        selected_observations = []

        selected_reports = reports

    elif operation == "observation":

        if len(observations) != 1:
            raise BackupError(
                "An individual observation backup must contain "
                "exactly one observation."
            )

        if (
            observation_id is not None
            and observation_id != observations[0]["id"]
        ):
            raise BackupError(
                "The requested observation ID is not part of this backup."
            )

        # Associated reports are restored automatically.

    elif operation == "all_observations":

        if observation_id is not None:

            selected_observations = [
                row
                for row in observations
                if row["id"] == observation_id
            ]

            if not selected_observations:
                raise BackupError(
                    f"Observation #{observation_id} is not included "
                    "in this backup."
                )

            selected_ids = {
                row["id"]
                for row in selected_observations
            }

            selected_reports = [
                row
                for row in reports
                if row["observation_id"] in selected_ids
            ]

    else:

        raise BackupError(
            "Unsupported backup operation."
        )

    selected_observation_ids = {
        row["id"]
        for row in selected_observations
    }

    connection = None
    staged_images = []
    published_images = []

    try:

        # --------------------------------------------------
        # 1. Verify and stage image files
        # --------------------------------------------------

        staged_images = _prepare_restore_images(
            backup_directory,
            manifest,
            selected_observations,
        )

        # --------------------------------------------------
        # 2. Open the active database
        # --------------------------------------------------

        if not DATABASE_PATH.is_file():
            raise BackupError(
                "The active database does not exist."
            )

        connection = sqlite3.connect(
            str(DATABASE_PATH),
            timeout=10,
        )

        connection.row_factory = sqlite3.Row

        # Foreign keys must be enabled before the transaction starts.
        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            "BEGIN IMMEDIATE"
        )

        # --------------------------------------------------
        # 3. Check observation ID conflicts
        # --------------------------------------------------

        for observation in selected_observations:

            existing = connection.execute(
                "SELECT id FROM observations WHERE id = ?",
                (observation["id"],),
            ).fetchone()

            if existing:
                raise BackupError(
                    f"Observation #{observation['id']} already exists. "
                    "It was not overwritten."
                )

        # --------------------------------------------------
        # 4. Check report ID and relationship conflicts
        # --------------------------------------------------

        for report in selected_reports:

            existing_id = connection.execute(
                "SELECT id FROM reports WHERE id = ?",
                (report["id"],),
            ).fetchone()

            if existing_id:
                raise BackupError(
                    f"Report #{report['id']} already exists. "
                    "It was not overwritten."
                )

            existing_for_observation = connection.execute(
                """
                SELECT id
                FROM reports
                WHERE observation_id = ?
                """,
                (report["observation_id"],),
            ).fetchone()

            if existing_for_observation:
                raise BackupError(
                    f"Observation #{report['observation_id']} already has "
                    "a saved Report. No duplicate report was created."
                )

        # --------------------------------------------------
        # 5. Check that report observations exist
        # --------------------------------------------------

        for report in selected_reports:

            if report["observation_id"] not in selected_observation_ids:

                observation_exists = connection.execute(
                    "SELECT id FROM observations WHERE id = ?",
                    (report["observation_id"],),
                ).fetchone()

                if not observation_exists:
                    raise BackupError(
                        f"Report #{report['id']} cannot be restored because "
                        f"its History observation "
                        f"#{report['observation_id']} is missing."
                    )

        # --------------------------------------------------
        # 6. Restore observations
        # --------------------------------------------------

        for observation in selected_observations:

            _insert_record(
                connection,
                "observations",
                observation,
                OBSERVATION_COLUMNS,
            )

        # --------------------------------------------------
        # 7. Restore associated reports
        # --------------------------------------------------

        for report in selected_reports:

            _insert_record(
                connection,
                "reports",
                report,
                REPORT_COLUMNS,
            )

        # --------------------------------------------------
        # 8. Publish verified image files
        # --------------------------------------------------

        for item in staged_images:

            temporary_path = item["temporary_path"]
            destination_path = item["destination_path"]

            if destination_path.exists():
                raise BackupError(
                    f"Restore would overwrite an existing image: "
                    f"{destination_path.name}"
                )

            temporary_path.replace(destination_path)

            published_images.append(
                destination_path
            )

        # --------------------------------------------------
        # 9. Commit database transaction
        # --------------------------------------------------

        connection.commit()

        # --------------------------------------------------
        # 10. Prepare restore result
        # --------------------------------------------------

        restored_image_details = {
            observation_id: []
            for observation_id in selected_observation_ids
        }

        for item in staged_images:

            restored_image_details[
                item["observation_id"]
            ].append(item["image_type"])

        missing_image_entries = [
            entry
            for entry in manifest["images"]["missing_files"]
            if entry.get("observation_id") in selected_observation_ids
        ]

        return {
            "success": True,
            "backup_id": backup_id,
            "operation": operation,
            "restored_observations": [
                row["id"]
                for row in selected_observations
            ],
            "restored_reports": [
                row["id"]
                for row in selected_reports
            ],
            "restored_images": len(published_images),
            "restored_image_details": restored_image_details,
            "missing_images": missing_image_entries,
        }

    except BackupError:

        if connection is not None:
            try:
                connection.rollback()
            except sqlite3.Error:
                pass

        for path in published_images:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

        for item in staged_images:
            try:
                item["temporary_path"].unlink(missing_ok=True)
            except OSError:
                pass

        raise

    except (sqlite3.Error, OSError, ValueError, TypeError) as exc:

        if connection is not None:
            try:
                connection.rollback()
            except sqlite3.Error:
                pass

        for path in published_images:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

        for item in staged_images:
            try:
                item["temporary_path"].unlink(missing_ok=True)
            except OSError:
                pass

        raise BackupError(
            f"Restore failed. Database changes were rolled back: {exc}"
        ) from exc

    finally:

        if connection is not None:
            connection.close()
