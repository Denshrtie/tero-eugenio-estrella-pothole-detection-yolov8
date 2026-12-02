
import sqlite3
from pathlib import Path
from contextlib import contextmanager

# Backend storage paths
BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"
DATABASE_PATH = DATA_DIR / "observations.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_connection():
    """Create and return a connection to the SQLite database."""
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row

    # Enable foreign-key enforcement for every connection.
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


@contextmanager
def database_connection():
    """Provide a database connection and close it after use."""
    connection = get_connection()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database():
    """Create the observations and reports tables if they do not exist."""
    with database_connection() as connection:

        # Existing observations table.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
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

        # Reports reference existing observations.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observation_id INTEGER NOT NULL UNIQUE,
                saved_at TEXT NOT NULL,
                FOREIGN KEY (observation_id)
                    REFERENCES observations(id)
                    ON DELETE CASCADE
            )
            """
        )
