import pytest


@pytest.fixture(autouse=True)
def isolate_journal_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("JOURNAL_DB_PATH", str(tmp_path / "journal.db"))
    for key in (
        "JOURNAL_MEMORY",
        "OLLAMA_MODEL",
        "OLLAMA_EMBED_MODEL",
        "OLLAMA_HOST",
        "LLM_BACKEND",
        "LLM_BASE_URL",
        "LLM_EMBED_BASE_URL",
        "LLM_EMBED_API_KEY",
        "LLM_MODEL",
        "LLM_EMBED_MODEL",
        "LLM_API_KEY",
        "LLM_TIMEOUT",
        "OPENAI_BASE_URL",
        "OPENAI_EMBED_BASE_URL",
        "OPENAI_MODEL",
        "OPENAI_API_KEY",
        "JOURNAL_TONE",
        "JOURNAL_LENGTH",
    ):
        monkeypatch.delenv(key, raising=False)
