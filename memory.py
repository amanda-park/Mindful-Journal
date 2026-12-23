"""
Opt-in local memory for Mindful Journal.

Stores entries, structured analyses, mood check-ins, small practices, and
optional embeddings in a local SQLite file. Nothing leaves the device, and no
database file is created until the user enables memory.
"""

import json
import math
import os
import sqlite3
from array import array
from datetime import datetime, timedelta
from pathlib import Path

MOODS = {
    "Calm": {"valence": 1, "energy": 0},
    "Grateful": {"valence": 2, "energy": 0},
    "Hopeful": {"valence": 2, "energy": 1},
    "Tender": {"valence": 0, "energy": -1},
    "Tired": {"valence": -1, "energy": -2},
    "Anxious": {"valence": -2, "energy": 1},
    "Heavy": {"valence": -2, "energy": -1},
    "Restless": {"valence": -1, "energy": 2},
}
MOOD_LABELS = list(MOODS.keys())

PRACTICE_STATUSES = ("done", "partial", "not_yet", "skip")

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    prompt TEXT,
    entry TEXT NOT NULL,
    summary TEXT,
    analysis_json TEXT,
    risk_level TEXT,
    mood TEXT,
    mood_valence INTEGER,
    micro_practice TEXT,
    practice_status TEXT,
    practice_checked_at TEXT,
    embedding_model TEXT,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_entries_created_at ON entries(created_at);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


def default_db_path() -> Path:
    configured = os.getenv("JOURNAL_DB_PATH")
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parent / "data" / "journal.db"


def _pack_vector(values) -> bytes:
    return array("f", [float(v) for v in values]).tobytes()


def _unpack_vector(blob: bytes):
    values = array("f")
    values.frombytes(blob)
    return list(values)


def _cosine(a, b) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _analysis_to_dict(analysis):
    if analysis is None:
        return None
    if isinstance(analysis, dict):
        return analysis
    model_dump = getattr(analysis, "model_dump", None)
    if model_dump is not None:
        return model_dump()
    raise TypeError("analysis must be a dict, pydantic model, or None")


class MemoryStore:
    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path else default_db_path()

    def exists(self) -> bool:
        return self.db_path.exists()

    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def ensure_schema(self):
        with self._connect() as conn:
            conn.executescript(SCHEMA)
        return self

    def _read(self, sql, params=()):
        if not self.db_path.exists():
            return []
        try:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error:
            return []

    def get_setting(self, key, default=None):
        rows = self._read("SELECT value FROM meta WHERE key = ?", (key,))
        return rows[0]["value"] if rows else default

    def set_setting(self, key, value):
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )

    def save_entry(
        self,
        entry,
        prompt=None,
        analysis=None,
        mood=None,
        embedding=None,
        embedding_model=None,
        created_at=None,
    ):
        self.ensure_schema()
        analysis_data = _analysis_to_dict(analysis)
        created = created_at or datetime.now().isoformat(timespec="seconds")
        mood_label = mood if mood in MOODS else None
        valence = MOODS[mood_label]["valence"] if mood_label else None
        summary = analysis_data.get("summary") if analysis_data else None
        risk_level = analysis_data.get("risk_level") if analysis_data else None
        micro_practice = analysis_data.get("micro_practice") if analysis_data else None
        analysis_json = json.dumps(analysis_data) if analysis_data else None
        blob = _pack_vector(embedding) if embedding else None

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO entries (
                    created_at, prompt, entry, summary, analysis_json, risk_level,
                    mood, mood_valence, micro_practice, embedding_model, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created,
                    prompt,
                    entry,
                    summary,
                    analysis_json,
                    risk_level,
                    mood_label,
                    valence,
                    micro_practice,
                    embedding_model if blob else None,
                    blob,
                ),
            )
            return cursor.lastrowid

    def get_entries(self, limit=None):
        sql = "SELECT * FROM entries ORDER BY created_at DESC, id DESC"
        params = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (int(limit),)
        return self._read(sql, params)

    def get_entry(self, entry_id):
        rows = self._read("SELECT * FROM entries WHERE id = ?", (int(entry_id),))
        return rows[0] if rows else None

    def search_entries(self, query="", limit=10):
        query = (query or "").strip()
        if not query:
            return self.get_entries(limit=limit)
        like = f"%{query}%"
        return self._read(
            "SELECT * FROM entries "
            "WHERE entry LIKE ? OR prompt LIKE ? OR summary LIKE ? OR mood LIKE ? "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (like, like, like, like, int(limit)),
        )

    def update_entry_text(self, entry_id, entry):
        entry = (entry or "").strip()
        if not entry:
            raise ValueError("Entry text cannot be empty.")
        self.ensure_schema()
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE entries SET entry = ? WHERE id = ?",
                (entry, int(entry_id)),
            )
            return cursor.rowcount > 0

    def delete_entry(self, entry_id):
        if not self.db_path.exists():
            return False
        try:
            self.ensure_schema()
            with self._connect() as conn:
                cursor = conn.execute(
                    "DELETE FROM entries WHERE id = ?", (int(entry_id),)
                )
                return cursor.rowcount > 0
        except sqlite3.Error:
            return False

    def get_entry_count(self) -> int:
        rows = self._read("SELECT COUNT(*) AS count FROM entries")
        return rows[0]["count"] if rows else 0

    def get_stats(self):
        rows = self._read(
            "SELECT COUNT(*) AS count, MIN(created_at) AS first_at, "
            "MAX(created_at) AS last_at FROM entries"
        )
        if not rows or not rows[0]["count"]:
            return {"count": 0, "first_at": None, "last_at": None}
        return rows[0]

    def get_latest_open_practice(self):
        rows = self._read(
            """
            SELECT id, created_at, micro_practice FROM entries
            WHERE micro_practice IS NOT NULL AND TRIM(micro_practice) != ''
              AND practice_status IS NULL
            ORDER BY created_at DESC, id DESC LIMIT 1
            """
        )
        return rows[0] if rows else None

    def get_latest_practice(self):
        rows = self._read(
            """
            SELECT id, created_at, micro_practice, practice_status,
                   practice_checked_at FROM entries
            WHERE micro_practice IS NOT NULL AND TRIM(micro_practice) != ''
            ORDER BY created_at DESC, id DESC LIMIT 1
            """
        )
        return rows[0] if rows else None

    def set_practice_status(self, entry_id, status):
        if status not in PRACTICE_STATUSES:
            raise ValueError(f"Unknown practice status: {status}")
        self.ensure_schema()
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE entries SET practice_status = ?, practice_checked_at = ? "
                "WHERE id = ?",
                (status, datetime.now().isoformat(timespec="seconds"), int(entry_id)),
            )
            return cursor.rowcount > 0

    def find_similar(self, embedding, k=2, min_similarity=0.35, embedding_model=None):
        if not embedding:
            return []
        query = (
            "SELECT id, created_at, entry, summary, micro_practice, practice_status, "
            "embedding FROM entries WHERE embedding IS NOT NULL"
        )
        params = ()
        if embedding_model:
            query += " AND embedding_model = ?"
            params = (embedding_model,)
        rows = self._read(query, params)
        scored = []
        for row in rows:
            vector = _unpack_vector(row.pop("embedding"))
            similarity = _cosine(embedding, vector)
            if similarity >= min_similarity:
                row["similarity"] = round(similarity, 3)
                scored.append(row)
        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:k]

    def get_mood_trend(self, days=21):
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        rows = self._read(
            "SELECT created_at, mood, mood_valence FROM entries "
            "WHERE mood IS NOT NULL AND created_at >= ? ORDER BY created_at ASC",
            (cutoff,),
        )
        by_day = {}
        for row in rows:
            day = row["created_at"][:10]
            by_day.setdefault(day, []).append(row)
        trend = []
        for day in sorted(by_day):
            day_rows = by_day[day]
            valence = sum(r["mood_valence"] or 0 for r in day_rows) / len(day_rows)
            trend.append(
                {
                    "date": day,
                    "valence": round(valence, 2),
                    "mood": day_rows[-1]["mood"],
                    "count": len(day_rows),
                }
            )
        return trend

    def get_recent_entries_for_review(self, days=7):
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        return self._read(
            "SELECT id, created_at, prompt, entry, summary, mood, micro_practice, "
            "practice_status, risk_level FROM entries "
            "WHERE created_at >= ? ORDER BY created_at ASC",
            (cutoff,),
        )

    def export_json(self):
        entries = []
        for row in self.get_entries():
            analysis = None
            if row.get("analysis_json"):
                try:
                    analysis = json.loads(row["analysis_json"])
                except json.JSONDecodeError:
                    analysis = None
            entries.append(
                {
                    "id": row["id"],
                    "created_at": row["created_at"],
                    "prompt": row["prompt"],
                    "entry": row["entry"],
                    "analysis": analysis,
                    "mood": row["mood"],
                    "micro_practice": row["micro_practice"],
                    "practice_status": row["practice_status"],
                    "practice_checked_at": row["practice_checked_at"],
                }
            )
        return json.dumps(
            {
                "exported_at": datetime.now().isoformat(timespec="seconds"),
                "format": "mindful-journal-history-v1",
                "entries": entries,
            },
            indent=2,
            ensure_ascii=False,
        )

    def delete_all(self):
        if not self.db_path.exists():
            return 0
        try:
            self.ensure_schema()
            with self._connect() as conn:
                count = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
                conn.execute("DELETE FROM entries")
                return count
        except sqlite3.Error:
            return 0
