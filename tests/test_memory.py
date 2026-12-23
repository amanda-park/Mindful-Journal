import json
from datetime import datetime, timedelta

import pytest

from memory import MemoryStore


def _iso(days_ago=0, hour=9):
    value = datetime.now() - timedelta(days=days_ago)
    return value.replace(hour=hour, minute=0, second=0, microsecond=0).isoformat(
        timespec="seconds"
    )


SAMPLE_ANALYSIS = {
    "summary": "A steady, reflective day.",
    "micro_practice": "Take a five-minute walk.",
    "risk_level": "none",
}


def test_no_database_file_until_first_write(tmp_path):
    db_path = tmp_path / "nested" / "journal.db"
    store = MemoryStore(db_path)

    assert not store.exists()
    assert store.get_entries() == []
    assert store.get_entry_count() == 0
    assert store.get_mood_trend() == []
    assert store.get_setting("memory_enabled") is None
    assert not db_path.exists()


def test_save_entry_roundtrip_and_stats(tmp_path):
    store = MemoryStore(tmp_path / "journal.db")
    entry_id = store.save_entry(
        "Today I felt anxious.",
        prompt="What worried you?",
        analysis=SAMPLE_ANALYSIS,
        mood="Anxious",
        embedding=[1.0, 0.0],
        embedding_model="nomic-embed-text:latest",
        created_at=_iso(1),
    )

    assert entry_id == 1
    entry = store.get_entries()[0]
    assert entry["entry"] == "Today I felt anxious."
    assert entry["summary"] == "A steady, reflective day."
    assert entry["mood"] == "Anxious"
    assert entry["mood_valence"] == -2
    assert entry["micro_practice"] == "Take a five-minute walk."
    assert json.loads(entry["analysis_json"])["risk_level"] == "none"
    assert entry["embedding_model"] == "nomic-embed-text:latest"
    assert store.get_entry_count() == 1

    stats = store.get_stats()
    assert stats["count"] == 1
    assert stats["first_at"] == _iso(1)


def test_find_similar_ranks_and_thresholds(tmp_path):
    store = MemoryStore(tmp_path / "journal.db")
    store.save_entry("first", embedding=[1.0, 0.0], created_at=_iso(3))
    store.save_entry("second", embedding=[0.8, 0.2], created_at=_iso(2))
    store.save_entry("third", embedding=[0.0, 1.0], created_at=_iso(1))

    results = store.find_similar([1.0, 0.0], k=2, min_similarity=0.3)
    assert [item["entry"] for item in results] == ["first", "second"]
    assert results[0]["similarity"] == 1.0
    assert results[0]["similarity"] > results[1]["similarity"]
    assert store.find_similar([], k=2) == []


def test_find_similar_can_filter_by_embedding_model(tmp_path):
    store = MemoryStore(tmp_path / "journal.db")
    store.save_entry(
        "old model",
        embedding=[1.0, 0.0],
        embedding_model="nomic-embed-text:latest",
        created_at=_iso(2),
    )
    store.save_entry(
        "new model",
        embedding=[0.9, 0.1],
        embedding_model="embeddinggemma-2",
        created_at=_iso(1),
    )

    results = store.find_similar(
        [1.0, 0.0], embedding_model="embeddinggemma-2", min_similarity=0.3
    )
    assert [item["entry"] for item in results] == ["new model"]


def test_practice_loop_status_updates(tmp_path):
    store = MemoryStore(tmp_path / "journal.db")
    first_id = store.save_entry(
        "first", analysis=SAMPLE_ANALYSIS, created_at=_iso(2)
    )
    open_practice = store.get_latest_open_practice()
    assert open_practice["id"] == first_id
    assert open_practice["micro_practice"] == "Take a five-minute walk."

    with pytest.raises(ValueError):
        store.set_practice_status(first_id, "unknown")

    assert store.set_practice_status(first_id, "done") is True
    assert store.get_latest_open_practice() is None
    latest = store.get_latest_practice()
    assert latest["practice_status"] == "done"
    assert latest["practice_checked_at"]

    second_id = store.save_entry(
        "second",
        analysis={"summary": "s", "micro_practice": "Breathe once.", "risk_level": "none"},
        created_at=_iso(0),
    )
    assert store.get_latest_open_practice()["id"] == second_id


def test_mood_trend_aggregates_by_day(tmp_path):
    store = MemoryStore(tmp_path / "journal.db")
    store.save_entry("a", mood="Grateful", created_at=_iso(2, hour=8))
    store.save_entry("b", mood="Anxious", created_at=_iso(2, hour=20))
    store.save_entry("c", mood="Calm", created_at=_iso(1, hour=9))
    store.save_entry("old", mood="Heavy", created_at=_iso(30, hour=9))
    store.save_entry("none", mood=None, created_at=_iso(1, hour=10))

    trend = store.get_mood_trend(days=7)
    assert len(trend) == 2
    assert trend[0]["date"] == _iso(2)[:10]
    assert trend[0]["valence"] == 0.0
    assert trend[0]["mood"] == "Anxious"
    assert trend[0]["count"] == 2
    assert trend[1]["mood"] == "Calm"
    assert trend[1]["valence"] == 1.0


def test_recent_entries_for_review_filters_old(tmp_path):
    store = MemoryStore(tmp_path / "journal.db")
    store.save_entry("recent", created_at=_iso(1))
    store.save_entry("old", created_at=_iso(20))

    rows = store.get_recent_entries_for_review(days=7)
    assert [row["entry"] for row in rows] == ["recent"]


def test_settings_persist_across_instances(tmp_path):
    db_path = tmp_path / "journal.db"
    store = MemoryStore(db_path)
    store.set_setting("memory_enabled", "1")
    assert MemoryStore(db_path).get_setting("memory_enabled") == "1"
    store.set_setting("memory_enabled", "0")
    assert MemoryStore(db_path).get_setting("memory_enabled") == "0"


def test_search_update_and_delete_single_entry(tmp_path):
    store = MemoryStore(tmp_path / "journal.db")
    first_id = store.save_entry(
        "A hard morning at work.",
        prompt="What worried you?",
        analysis={"summary": "Work worry.", "risk_level": "none"},
        mood="Anxious",
        created_at=_iso(2),
    )
    second_id = store.save_entry(
        "A calm walk by the river.",
        prompt="What helped?",
        analysis={"summary": "A walk helped.", "risk_level": "none"},
        mood="Calm",
        created_at=_iso(1),
    )

    assert [row["id"] for row in store.search_entries("worried")] == [first_id]
    assert [row["id"] for row in store.search_entries("river")] == [second_id]
    assert {row["id"] for row in store.search_entries("Calm")} == {second_id}
    assert len(store.search_entries("")) == 2
    assert store.search_entries("nothing matches") == []
    assert store.get_entry(first_id)["entry"] == "A hard morning at work."

    assert store.update_entry_text(first_id, "A hard morning, edited.") is True
    assert store.get_entry(first_id)["entry"] == "A hard morning, edited."
    with pytest.raises(ValueError):
        store.update_entry_text(first_id, "   ")
    assert store.update_entry_text(9999, "Missing") is False

    assert store.delete_entry(first_id) is True
    assert store.get_entry(first_id) is None
    assert store.get_entry_count() == 1
    assert store.delete_entry(9999) is False


def test_search_and_delete_without_database_are_safe(tmp_path):
    store = MemoryStore(tmp_path / "missing" / "journal.db")
    assert store.search_entries("anything") == []
    assert store.delete_entry(1) is False
    assert not store.exists()


def test_export_json_and_delete_all(tmp_path):
    store = MemoryStore(tmp_path / "journal.db")
    store.save_entry(
        "an entry", analysis=SAMPLE_ANALYSIS, mood="Calm", created_at=_iso(1)
    )

    exported = json.loads(store.export_json())
    assert exported["format"] == "mindful-journal-history-v1"
    assert exported["entries"][0]["entry"] == "an entry"
    assert exported["entries"][0]["analysis"]["summary"] == "A steady, reflective day."
    assert "embedding" not in exported["entries"][0]

    assert store.delete_all() == 1
    assert store.get_entry_count() == 0
    assert store.get_entries() == []
