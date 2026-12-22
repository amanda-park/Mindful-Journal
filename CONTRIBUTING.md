# Contributing

Thanks for taking a look at Mindful Journal. Pull requests are welcome; issues are not actively
monitored, so fork the repo if you want to take it in a different direction.

## Development setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
pip install -r requirements-dev.txt
```

A local model server is optional for UI work. The app supports native Ollama and
OpenAI-compatible local endpoints (LM Studio, llama.cpp server, vLLM, LocalAI, Jan), and falls
back to prompt-only journaling when neither is reachable.

## Run the app

```bash
streamlit run app.py
```

To exercise the AI features locally:

```bash
ollama pull gemma4              # or qwen4
ollama pull nomic-embed-text    # optional: related-entry retrieval
ollama list
streamlit run app.py
```

## Checks

```bash
ruff check .
pytest
python evals/run_evals.py --backend mock
```

Run the eval harness against a live local model when you want a qualitative check (it uses
`OLLAMA_MODEL` or, with `LLM_BACKEND=openai`, `LLM_MODEL` and `LLM_BASE_URL`):

```bash
python evals/run_evals.py --backend live
python evals/run_evals.py --compare qwen4,gemma4
```

CI runs lint, tests, and the mock eval self-check across Python 3.10 and 3.12.

## Guidelines

- Keep `requirements.txt` limited to direct runtime dependencies with pinned versions.
- Add or update tests for behavior changes. Smoke tests use `streamlit.testing.v1.AppTest` and do not require a running Ollama server.
- Never commit journal entries, local SQLite files (`data/`, `*.db`), personal exports, `.env` files, or other sensitive data.
- Keep local memory opt-in and local-only: tests isolate `JOURNAL_DB_PATH` in `tests/conftest.py`, and memory must not create a file while disabled.
- Keep the local-first privacy model intact: no telemetry, no accounts, no CDN requests, and no calls to hosted LLM APIs.
- Update screenshots in `docs/screenshots/` when the UI changes.
