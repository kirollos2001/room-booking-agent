"""
Long-term preference store backed by SQLite.

Database file: data/preferences.db
Tables: guests, preferences, bookings

No ORM — plain sqlite3 from the standard library, zero extra dependencies.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DEFAULT_DB_PATH = Path(__file__).parent / "data" / "preferences.db"


class PreferenceStore:

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ---------------------------------------------------------------- helpers
    @contextmanager
    def _conn(self):
        """Yield a connection with WAL mode (safe for concurrent writes)."""
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row        # access columns by name
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    @staticmethod
    def _normalize(name: str) -> str:
        return " ".join(name.strip().lower().split())

    # ------------------------------------------------------------ schema init
    def _init_db(self) -> None:
        with self._conn() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS guests (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    name_key   TEXT    NOT NULL UNIQUE,
                    guest_name TEXT    NOT NULL,
                    last_seen  TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS preferences (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    guest_id   INTEGER NOT NULL REFERENCES guests(id),
                    preference TEXT    NOT NULL,
                    created_at TEXT    NOT NULL,
                    UNIQUE(guest_id, preference)   -- no duplicate prefs
                );

                CREATE TABLE IF NOT EXISTS bookings (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    guest_id     INTEGER NOT NULL REFERENCES guests(id),
                    booking_json TEXT    NOT NULL,
                    created_at   TEXT    NOT NULL
                );
            """)

    # ---------------------------------------------------------- public API
    def get_profile(self, guest_name: str) -> Optional[dict]:
        """Return full profile dict for a guest, or None if not found."""
        key = self._normalize(guest_name)

        with self._conn() as con:
            # Fetch guest row
            row = con.execute(
                "SELECT * FROM guests WHERE name_key = ?", (key,)
            ).fetchone()

            if not row:
                return None

            guest_id = row["id"]

            # Fetch preferences (ordered by insertion)
            pref_rows = con.execute(
                "SELECT preference FROM preferences "
                "WHERE guest_id = ? ORDER BY id",
                (guest_id,)
            ).fetchall()

            # Fetch bookings (ordered oldest → newest)
            booking_rows = con.execute(
                "SELECT booking_json FROM bookings "
                "WHERE guest_id = ? ORDER BY id",
                (guest_id,)
            ).fetchall()

        return {
            "guest_name":  row["guest_name"],
            "last_seen":   row["last_seen"],
            "preferences": [r["preference"] for r in pref_rows],
            "bookings":    [json.loads(r["booking_json"]) for r in booking_rows],
        }

    def save_preferences(
        self,
        guest_name: str,
        preferences: list[str] | None = None,
        last_booking: Optional[dict] = None,
    ) -> dict:
        """Upsert guest profile, merge preferences, append booking."""
        if not guest_name or not guest_name.strip():
            return {"saved": False, "reason": "empty guest_name"}

        key       = self._normalize(guest_name)
        now       = datetime.now(timezone.utc).isoformat()
        incoming  = preferences or []

        with self._conn() as con:
            # Upsert guest row
            con.execute("""
                INSERT INTO guests (name_key, guest_name, last_seen)
                VALUES (?, ?, ?)
                ON CONFLICT(name_key) DO UPDATE SET
                    guest_name = excluded.guest_name,
                    last_seen  = excluded.last_seen
            """, (key, guest_name.strip(), now))

            guest_id = con.execute(
                "SELECT id FROM guests WHERE name_key = ?", (key,)
            ).fetchone()["id"]

            # Insert new preferences — IGNORE duplicates (UNIQUE constraint)
            for pref in incoming:
                if pref and pref.strip():
                    con.execute("""
                        INSERT OR IGNORE INTO preferences
                            (guest_id, preference, created_at)
                        VALUES (?, ?, ?)
                    """, (guest_id, pref.strip(), now))

            # Append booking record
            if last_booking:
                con.execute("""
                    INSERT INTO bookings (guest_id, booking_json, created_at)
                    VALUES (?, ?, ?)
                """, (guest_id, json.dumps(last_booking), now))

            # Read back merged state
            merged = [
                r["preference"] for r in con.execute(
                    "SELECT preference FROM preferences "
                    "WHERE guest_id = ? ORDER BY id",
                    (guest_id,)
                ).fetchall()
            ]
            bookings_count = con.execute(
                "SELECT COUNT(*) AS c FROM bookings WHERE guest_id = ?",
                (guest_id,)
            ).fetchone()["c"]

        return {
            "saved":          True,
            "guest_name":     guest_name.strip(),
            "preferences":    merged,
            "bookings_count": bookings_count,
        }

    def list_all(self) -> list[dict]:
        """Return all guest profiles (useful for debugging)."""
        with self._conn() as con:
            guests = con.execute("SELECT name_key FROM guests").fetchall()
        return [self.get_profile(row["name_key"]) for row in guests]