from __future__ import annotations

import sqlite3
import logging
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "support.db"
logger = logging.getLogger(__name__)


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they don't exist yet."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     TEXT    NOT NULL,
                query       TEXT    NOT NULL,
                resolution  TEXT    NOT NULL,
                timestamp   TEXT    NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_user_id ON user_history (user_id)")
        conn.commit()
    logger.info("database | init_db complete | path=%s", DB_PATH)


def save_history(user_id: str, query: str, resolution: str) -> None:
    """Persist one support interaction to the database."""
    ts = datetime.now().isoformat()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO user_history (user_id, query, resolution, timestamp) VALUES (?, ?, ?, ?)",
            (user_id, query, resolution, ts),
        )
        conn.commit()
    logger.info("database | saved history | user_id=%s | query=%r", user_id, query[:60])


def get_history(user_id: str, limit: int = 10) -> list[dict]:
    """Retrieve the most recent support interactions for a user."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT query, resolution, timestamp FROM user_history WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    logger.info("database | get_history | user_id=%s | records=%d", user_id, len(rows))
    return [dict(r) for r in rows]


# Initialise on import
init_db()
