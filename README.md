# Mindful Journal

[![CI](https://github.com/amanda-park/Mindful-Journal/actions/workflows/ci.yml/badge.svg)](https://github.com/amanda-park/Mindful-Journal/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A Streamlit journaling app that runs a local language model against your writing. Write from a daily
prompt or a guided CBT, ACT, or Kegan-style format. The model returns a structured reflection:
emotions and evidence, thinking patterns, reframes, questions, one practice, a first-person
narrative, and an optional wider-view lens. From there you can talk it through, save the page, or
leave it as a plain writing session when no model is running.

![Mindful Journal landing screen](docs/screenshots/landing.png)

![Mindful Journal demo](docs/demo.gif)

## What it does

- **Six writing formats**: Free write, Thought record (CBT), Values check-in (ACT), Evening review,
  Immunity to change (Kegan & Lahey), and Perspective shift (constructive-developmental).
- **36 daily prompts** with a no-repeat rotation when you ask for another.
- **Dive deeper first**: before reflecting, you can answer up to three focused questions, edit the
  synthesized entry, and then run the analysis on your own words.
- **Structured reflection**: responses are validated against a Pydantic schema, so the UI can show
  each part separately instead of one block of generated text. If the JSON is malformed, your entry
  stays put and you can retry or switch models.
- **Follow-up chat**: streaming, multi-turn conversation with five styles (Listen, Reframe, Next
  step, Ask me questions, Dive deeper). Settings let you choose a tone and response length.
- **Opt-in memory**: a local SQLite file stores pages, moods, analyses, and practices. Past pages
  support search, edits, single-page Markdown export, and deletion; there is also bulk JSON export.
  An optional follow-through loop asks how last session's practice went, and local embeddings find
  related entries.
- **Mood and weekly review**: a 14-day mood strip, plus a validated weekly review of recurring
  themes, what helped, and one experiment for the week ahead.
- **Local model backends**: Ollama (default), or any OpenAI-compatible local server such as LM
  Studio, llama.cpp, vLLM, LocalAI, or Jan. Settings includes a model picker.
- **Safety and evaluation**: a conservative crisis-language check runs before the model and works
  offline. The eval harness ships with synthetic cases, scoring rules, a mock backend, and a
  model-comparison command.

## Screenshots

| Structured reflection and wider view | Follow-up conversation |
| --- | --- |
| ![Structured reflection](docs/screenshots/analysis.png) | ![Follow-up conversation](docs/screenshots/conversation.png) |

| Memory, follow-through, and mood trend | Weekly review |
| --- | --- |
| ![Memory and follow-through](docs/screenshots/memory.png) | ![Weekly reflection](docs/screenshots/weekly.png) |

| Past pages: search, edit, export, delete | Settings and companion voice |
| --- | --- |
| ![Past pages](docs/screenshots/past_pages.png) | ![Settings and companion voice](docs/screenshots/settings.png) |

![Guided thought record](docs/screenshots/guided.png)

## How it fits together

```mermaid
flowchart LR
    UI["app.py + ui.py<br/>Streamlit pages"] --> Analysis["llm_analyzer.py<br/>schemas, prompts, streaming"]
    Analysis --> LLM["Ollama or OpenAI-compatible local server"]
    UI --> Memory["memory.py<br/>opt-in SQLite + embeddings"]
    UI --> Safety["safety.py<br/>crisis-language check"]
    UI --> Content["frameworks.py + prompts.py"]
```

`app.py` holds the page flow and session state, `llm_analyzer.py` handles structured output,
embeddings, weekly reviews, and streaming, and `local_llm.py` resolves the active backend. With
memory off, nothing is written to disk; session state lives in memory only.

## Quick start

You need Python 3.10+. A local model runtime is optional if you only want to write and export
entries.

```bash
git clone https://github.com/amanda-park/Mindful-Journal.git
cd Mindful-Journal

python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints, usually `http://localhost:8501`.

## Local model setup

Pick a backend with `LLM_BACKEND`.

### Ollama

1. Install [Ollama](https://ollama.com/download) and make sure it is running.
2. Pull a chat model and, optionally, an embedding model:

   ```bash
   ollama pull gemma4
   ollama pull nomic-embed-text   # optional, for related entries
   ```

3. Open Settings in the app to choose a model. If you pulled several, save your choice and click
   **Switch model**. Enable **Journal memory** there when you want pages stored locally.

`qwen4` is another good default. The app falls back to a compatible installed Ollama model if the
configured one is missing. Smaller options include `gemma3:4b` (~3.3 GB) and `gemma3:1b` (~0.8 GB).

### Other local servers

Use this for LM Studio, llama.cpp server, vLLM, LocalAI, Jan, or another server exposing
`/v1/models` and `/v1/chat/completions` (plus `/v1/embeddings` if you want related entries):

```bash
export LLM_BACKEND=openai
export LLM_BASE_URL=http://localhost:1234/v1   # LM Studio default
export LLM_MODEL=your-loaded-model-id           # optional; first model is used if unset
# export LLM_API_KEY=local                      # only if your server requires a token
export LLM_EMBED_MODEL=embeddinggemma-2         # optional
# export LLM_EMBED_BASE_URL=http://localhost:8081/v1  # optional separate embedding server
streamlit run app.py
```

If your chat server swaps models (for example llama-swap) and you want related-entry embeddings to
stay available, run a separate small embedding server on another port and set `LLM_EMBED_BASE_URL`.
For llama.cpp, start a dedicated CPU embedding server so it does not compete for chat VRAM; for
example:

```bash
llama-server -m embeddinggemma-2-Q8_0.gguf --alias embeddinggemma-2 --host 127.0.0.1 --port 8081 \
  --embeddings --pooling mean --embd-normalize 2 -ngl 0 -c 8192
```

Then point `LLM_EMBED_BASE_URL` at `http://127.0.0.1:8081/v1` and `LLM_EMBED_MODEL` at
`embeddinggemma-2`. EmbeddingGemma 2 uses a symmetric similarity task prefix, which Mindful Journal
adds automatically for that model. Existing legacy `ollama` settings remain supported.

| Runtime | Typical `LLM_BASE_URL` |
| --- | --- |
| LM Studio | `http://localhost:1234/v1` |
| llama.cpp server | `http://localhost:8080/v1` |
| vLLM | `http://localhost:8000/v1` |
| LocalAI | `http://localhost:8080/v1` |
| Jan | `http://localhost:1337/v1` |

The client asks for JSON-schema output first, then falls back to JSON mode and a plain prompt if the
server does not support the schema field.

### Configuration

Set variables in your shell before starting the app. See [`.env.example`](.env.example) for a
starting point.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_BACKEND` | `ollama` | `ollama` or `openai` (aliases: `lmstudio`, `llamacpp`, `vllm`, `localai`, `jan`). |
| `LLM_BASE_URL` | `http://localhost:1234/v1` | Base URL for an OpenAI-compatible server. |
| `LLM_MODEL` | auto-detected | Chat model on an OpenAI-compatible server. |
| `LLM_EMBED_MODEL` | auto-detected | Embedding model for related entries. |
| `LLM_EMBED_BASE_URL` | `LLM_BASE_URL` | Optional separate OpenAI-compatible embedding endpoint. |
| `LLM_API_KEY` | unset | Optional bearer token for a local server. Sent only to that server. |
| `LLM_EMBED_API_KEY` | `LLM_API_KEY` | Optional bearer token for a separate embedding endpoint. |
| `LLM_TIMEOUT` | `180` | Request timeout in seconds. |
| `OLLAMA_MODEL` | `gemma4` | Chat model for Ollama. |
| `OLLAMA_EMBED_MODEL` | auto-detected | Embedding model for Ollama. |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server address. |
| `JOURNAL_DB_PATH` | `data/journal.db` | Location of the opt-in SQLite file. |
| `JOURNAL_MEMORY` | unset | Set to `1` to start with memory enabled. |
| `JOURNAL_TONE` | `warm` | `warm`, `direct`, `curious`, or `practical`. |
| `JOURNAL_LENGTH` | `balanced` | `brief`, `balanced`, or `detailed`. |

## Guided formats and lenses

| Format | What it asks |
| --- | --- |
| Free write | Today's prompt and one open page. |
| Thought record (CBT) | What happened, the thought that hooked you, what you felt, evidence on both sides, and a more balanced view. |
| Values check-in (ACT) | What matters now, where you moved toward it, what pulled you away, and one small step. |
| Evening review | What went well, what was hard, what you noticed, and what to carry into tomorrow. |
| Immunity to change (Kegan & Lahey) | An improvement goal, behaviors working against it, hidden commitments, the big assumption behind them, and one small test. |
| Perspective shift | What you are inside of, what it might be protecting, what you see from further back, and one stretch from that wider view. |

Field answers are combined into one entry for analysis, export, and memory. The reflection also
draws on three lenses: CBT (patterns and evidence), ACT (values and small steps), and
constructive-developmental theory (what you are subject to versus what you can take as object). The
"Wider view" section is a prompt for perspective, not a stage assessment or diagnosis. The app does
not assign a Kegan stage, level, or type.

## Evaluation harness

`evals/` runs synthetic journal entries through analysis and weekly review, then checks schema
validity, risk handling, evidence grounding, required sections, narrative and wider-view presence,
and guardrails against diagnostic language or unsafe HTML.

```bash
python evals/run_evals.py --backend mock     # deterministic, no local model needed
python evals/run_evals.py --backend live     # uses your configured local model
python evals/run_evals.py --backend live --json
python evals/run_evals.py --list-cases
```

Use `--compare` to test models on your machine. It discovers chat models from the configured
endpoint, or you can pass a comma-separated list:

```bash
python evals/run_evals.py --compare
python evals/run_evals.py --compare qwen4,gemma4,llama3.2 --json
```

```text
Model                    Cases        Checks  Pass rate
-------------------------------------------------------
qwen4:latest              9/9      119/119       100%
gemma4:latest             8/9      115/119        89%
```

The command exits 0 only when every compared model passes every case. The mock backend is there for
CI and harness development; the live run tells you how a particular local model is doing.

## Privacy and safety

- Entries are sent only to the endpoint you configure. If you set a LAN or remote `LLM_BASE_URL`,
  they go to that address, so keep it somewhere you trust.
- There are no accounts, analytics, telemetry, or hosted model calls. Streamlit usage statistics are
  disabled in `.streamlit/config.toml`, and fonts are bundled in `assets/fonts/`.
- Memory is opt-in. With memory off, no database or file is created. When enabled, data goes to a
  gitignored SQLite file at `data/journal.db` (or `JOURNAL_DB_PATH`). You can delete it from
  Settings.
- A keyword check runs before the model and overrides its risk level when it fires. It can miss
  indirect signals and can misfire on figures of speech, so treat it as a safety net rather than an
  assessment.
- This is a self-reflection tool, not a therapist or medical advice. Model output can be wrong. If
  you are in immediate danger, contact local emergency services. In the US and Canada, call or text
  **988**; in the UK and Ireland, Samaritans is at **116 123**. More numbers are listed at
  [findahelpline.com](https://findahelpline.com).
- Please do not paste journal entries into public GitHub issues or pull requests.
- Do not put the Streamlit server on a public network without adding authentication and transport
  security.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
python evals/run_evals.py --backend mock
```

The suite drives the Streamlit app with `streamlit.testing.v1.AppTest` (no model server needed),
mocks both backend clients, and uses a temporary SQLite file through `tests/conftest.py`. CI runs
lint, tests, and the mock eval on Python 3.10 and 3.12.

```text
.
├── app.py                  # Page flow, session state, past pages, chat, export
├── llm_analyzer.py         # Pydantic schemas, structured analysis, embeddings, weekly review
├── local_llm.py            # Backend config and OpenAI-compatible local client
├── frameworks.py           # Guided formats and entry composition
├── memory.py               # Opt-in SQLite store, retrieval, mood trends, export/delete
├── safety.py               # Crisis-language check
├── ui.py                   # Theme loader, escaped HTML cards, tabs, related entries
├── prompts.py              # Daily prompts
├── assets/                 # CSS and bundled fonts
├── evals/                  # Cases, scoring, live runner, mock backend
├── tests/                  # Unit, harness, and AppTest smoke tests
└── docs/                   # Demo GIF and screenshots
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for local checks.

## Limitations and next steps

This is a single-user local Streamlit app. There is no authentication, mobile layout, or encryption
at rest yet. If it moves beyond personal use, a desktop wrapper and encrypted storage are the
obvious next pieces; otherwise the main open question is which local models handle the reflection
prompts best.

## License

[MIT](LICENSE) © 2026 Amanda Park
