import io
import json
from urllib.error import HTTPError

import pytest

import llm_analyzer
import local_llm
from local_llm import (
    OpenAICompatibleClient,
    resolve_backend_name,
    resolve_base_url,
    resolve_embed_base_url,
)


class FakeHeaders(dict):
    def get_content_type(self):
        return str(self.get("Content-Type", "application/json")).split(";")[0].strip().lower()


class FakeResponse:
    def __init__(self, payload=None, lines=None, content_type="application/json"):
        self._body = (
            payload
            if isinstance(payload, bytes)
            else json.dumps(payload if payload is not None else {}).encode("utf-8")
        )
        self._lines = lines or []
        self.headers = FakeHeaders({"Content-Type": content_type})

    def read(self):
        return self._body

    def close(self):
        pass

    def __iter__(self):
        return iter(self._lines)


def make_opener(responses):
    calls = []
    queue = list(responses)

    def fake_urlopen(request, timeout=None):
        calls.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return fake_urlopen, calls


def test_resolve_backend_name_supports_aliases(monkeypatch):
    assert resolve_backend_name() == "ollama"
    for alias in ("openai", "openai-compatible", "lmstudio", "llama.cpp", "vllm", "localai", "jan"):
        assert resolve_backend_name(alias) == "openai"
    monkeypatch.setenv("LLM_BACKEND", "LM Studio")
    with pytest.raises(ValueError, match="Unknown LLM_BACKEND"):
        resolve_backend_name()
    monkeypatch.setenv("LLM_BACKEND", "lmstudio")
    assert resolve_backend_name() == "openai"


def test_resolve_base_url_defaults(monkeypatch):
    assert resolve_base_url("openai") == "http://localhost:1234/v1"
    assert resolve_base_url("ollama") == "http://localhost:11434"
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8080/v1/")
    assert resolve_base_url("openai") == "http://localhost:8080/v1"
    monkeypatch.setenv("OLLAMA_HOST", "localhost:11434")
    assert resolve_base_url("ollama") == "http://localhost:11434"


def test_resolve_embed_base_url_falls_back_and_overrides(monkeypatch):
    assert resolve_embed_base_url("openai", "http://localhost:8080/v1") == (
        "http://localhost:8080/v1"
    )
    monkeypatch.setenv("LLM_EMBED_BASE_URL", "http://localhost:8081/v1/")
    assert resolve_embed_base_url("openai", "http://localhost:8080/v1") == (
        "http://localhost:8081/v1"
    )
    assert resolve_embed_base_url("ollama", "http://localhost:11434") == (
        "http://localhost:11434"
    )


def test_openai_client_lists_models(monkeypatch):
    response = FakeResponse({"data": [{"id": "qwen2.5-7b-instruct"}, {"id": "local-embed"}]})
    opener, calls = make_opener([response])
    monkeypatch.setattr(local_llm, "urlopen", opener)
    client = OpenAICompatibleClient(base_url="http://localhost:1234/v1")
    assert client.list_models() == ["qwen2.5-7b-instruct", "local-embed"]
    assert calls[0].full_url == "http://localhost:1234/v1/models"


def test_openai_client_chat_json_sends_schema(monkeypatch):
    response = FakeResponse(
        {"choices": [{"message": {"content": '{"summary": "ok"}'}}]}
    )
    opener, calls = make_opener([response])
    monkeypatch.setattr(local_llm, "urlopen", opener)
    client = OpenAICompatibleClient(base_url="http://localhost:1234/v1", api_key="secret")
    schema = {"type": "object", "properties": {"summary": {"type": "string"}}}
    content = client.chat_json(
        "model-a",
        [{"role": "system", "content": "Be warm."}, {"role": "user", "content": "Hi"}],
        schema=schema,
        label="analysis",
        options={"temperature": 0.4},
    )
    assert content == '{"summary": "ok"}'
    request = calls[0]
    assert request.full_url == "http://localhost:1234/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer secret"
    payload = json.loads(request.data.decode("utf-8"))
    assert payload["model"] == "model-a"
    assert payload["temperature"] == 0.4
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["schema"] == schema
    assert "JSON schema" in payload["messages"][0]["content"]
    assert payload["messages"][0]["content"].startswith("Be warm.")


def test_openai_client_chat_json_falls_back_on_400(monkeypatch):
    error = HTTPError(
        "http://localhost:1234/v1/chat/completions",
        400,
        "Bad Request",
        {},
        io.BytesIO(b'{"error": "unsupported response_format"}'),
    )
    response = FakeResponse(
        {"choices": [{"message": {"content": '{"summary": "fallback"}'}}]}
    )
    opener, calls = make_opener([error, response])
    monkeypatch.setattr(local_llm, "urlopen", opener)
    client = OpenAICompatibleClient(base_url="http://localhost:1234/v1")
    content = client.chat_json(
        "model-a",
        [{"role": "user", "content": "Hi"}],
        schema={"type": "object"},
        label="analysis",
    )
    assert content == '{"summary": "fallback"}'
    assert len(calls) == 2
    second_payload = json.loads(calls[1].data.decode("utf-8"))
    assert second_payload["response_format"] == {"type": "json_object"}


def test_openai_client_stream_chat_parses_sse(monkeypatch):
    lines = [
        b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"lo"}}]}\n',
        b"data: [DONE]\n",
    ]
    response = FakeResponse(lines=lines, content_type="text/event-stream")
    opener, calls = make_opener([response])
    monkeypatch.setattr(local_llm, "urlopen", opener)
    client = OpenAICompatibleClient(base_url="http://localhost:1234/v1")
    chunks = list(
        client.stream_chat(
            "model-a",
            [{"role": "user", "content": "Hi"}],
            options={"temperature": 0.7},
        )
    )
    assert chunks == ["Hel", "lo"]
    payload = json.loads(calls[0].data.decode("utf-8"))
    assert payload["stream"] is True


def test_openai_client_chat_text(monkeypatch):
    response = FakeResponse({"choices": [{"message": {"content": "A steady reply."}}]})
    opener, calls = make_opener([response])
    monkeypatch.setattr(local_llm, "urlopen", opener)
    client = OpenAICompatibleClient(base_url="http://localhost:8000/v1")
    reply = client.chat_text(
        "model-a",
        [{"role": "user", "content": "Hi"}],
        options={"temperature": 0.7},
    )
    assert reply == "A steady reply."
    payload = json.loads(calls[0].data.decode("utf-8"))
    assert "stream" not in payload
    assert payload["temperature"] == 0.7


def test_openai_client_embed_reads_data_vector(monkeypatch):
    response = FakeResponse({"data": [{"embedding": [0.1, 0.2, 0.3]}]})
    opener, calls = make_opener([response])
    monkeypatch.setattr(local_llm, "urlopen", opener)
    client = OpenAICompatibleClient(base_url="http://localhost:8000/v1")
    assert client.embed(model="embed", input="hello") == {
        "embeddings": [[0.1, 0.2, 0.3]]
    }
    assert calls[0].full_url == "http://localhost:8000/v1/embeddings"


class FakeOpenAICompatClient:
    instances = []

    def __init__(self, base_url=None, api_key=None, timeout=None):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.chat_json_calls = []
        self.chat_text_calls = []
        self.stream_calls = []
        self.embed_calls = []
        FakeOpenAICompatClient.instances.append(self)

    def list_models(self):
        return ["qwen2.5:7b", "nomic-embed-text"]

    def chat_json(self, model, messages, schema, label="result", options=None):
        self.chat_json_calls.append(
            {"model": model, "messages": messages, "schema": schema, "label": label}
        )
        if label == "weekly_reflection":
            return json.dumps(
                {
                    "themes": ["Work confidence"],
                    "observations": "You kept showing up for small steps each day.",
                    "bright_spots": ["You tried a short walk."],
                    "experiment": "What would make Monday five percent lighter?",
                }
            )
        return json.dumps(
            {
                "summary": "A grounded reflection about a hard work moment.",
                "narrative": "Today I noticed I was anxious, and I handled it.",
                "emotions": [
                    {"name": "anxious", "intensity": 4, "evidence": "felt anxious"}
                ],
                "patterns": [
                    {
                        "name": "Mind reading",
                        "evidence": "she thinks I failed",
                        "note": "A guess, not a fact.",
                    }
                ],
                "strengths": [
                    {"name": "Self-awareness", "evidence": "I noticed it"}
                ],
                "reframes": [
                    {"thought": "I failed", "alternative": "It was one hard moment."}
                ],
                "questions": ["What would you tell a friend?"],
                "micro_practice": "Take a short walk.",
                "development": {
                    "subject": "You may be inside the first reaction.",
                    "object": "You can describe what happened clearly.",
                    "growing_edge": "Consider a wider view of the same moment.",
                    "question": "What would a wider view ask of you?",
                },
                "risk_level": "none",
                "risk_notes": "",
            }
        )

    def chat_text(self, model, messages, options=None):
        self.chat_text_calls.append({"model": model, "messages": messages})
        return "A steady reply."

    def stream_chat(self, model, messages, options=None):
        self.stream_calls.append({"model": model, "messages": messages})
        yield "A steady "
        yield "reply."

    def embed(self, model=None, input=None):  # noqa: A002
        self.embed_calls.append({"model": model, "input": input})
        return {"embeddings": [[0.5, 0.5]]}


def test_llm_analyzer_uses_openai_compatible_backend(monkeypatch):
    FakeOpenAICompatClient.instances = []
    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.setattr(llm_analyzer, "OpenAICompatibleClient", FakeOpenAICompatClient)
    analyzer = llm_analyzer.LLMAnalyzer()
    assert analyzer.backend == "openai"
    assert analyzer.backend_label == "OpenAI-compatible"
    assert analyzer.base_url == "http://localhost:8080/v1"
    assert analyzer.model_name == "qwen2.5:7b"
    assert analyzer.embedding_model_name() == "nomic-embed-text"
    assert analyzer.embed_text("hello") == [0.5, 0.5]

    result = analyzer.analyze_entry("Today I felt anxious about work.")
    assert isinstance(result, llm_analyzer.AnalysisResult)
    assert result.narrative.startswith("Today I noticed")
    assert result.development.growing_edge
    call = FakeOpenAICompatClient.instances[0].chat_json_calls[0]
    assert call["model"] == "qwen2.5:7b"
    assert "development" in call["schema"]["properties"]
    assert "narrative" in call["schema"]["properties"]

    review = analyzer.generate_weekly_review(
        [{"created_at": "2026-12-18", "entry": "A hard day."}]
    )
    assert isinstance(review, llm_analyzer.WeeklyReview)
    assert review.themes == ["Work confidence"]

    assert analyzer.continue_conversation([], "What next?") == "A steady reply."
    assert list(analyzer.stream_conversation([], "Tell me more.")) == [
        "A steady ",
        "reply.",
    ]


def test_llm_analyzer_openai_connection_error_is_clear(monkeypatch):
    class BrokenClient:
        def __init__(self, *args, **kwargs):
            self.base_url = kwargs.get("base_url")

        def list_models(self):
            raise ConnectionError("connection refused")

    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setattr(llm_analyzer, "OpenAICompatibleClient", BrokenClient)
    with pytest.raises(Exception, match="Failed to connect to local AI server"):
        llm_analyzer.LLMAnalyzer()


def test_llm_analyzer_openai_no_models_is_clear(monkeypatch):
    class EmptyClient(FakeOpenAICompatClient):
        def list_models(self):
            return []

    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setattr(llm_analyzer, "OpenAICompatibleClient", EmptyClient)
    with pytest.raises(Exception, match="No models available"):
        llm_analyzer.LLMAnalyzer()


def test_llm_analyzer_trusts_configured_embed_model_when_listing_fails(monkeypatch):
    class UnlistedEmbedClient(FakeOpenAICompatClient):
        def list_models(self):
            if self.base_url == "http://localhost:8081/v1":
                raise ConnectionError("listing unsupported")
            return ["qwen4-35b-a3b"]

    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.setenv("LLM_EMBED_BASE_URL", "http://localhost:8081/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen4-35b-a3b")
    monkeypatch.setenv("LLM_EMBED_MODEL", "embeddinggemma-2")
    monkeypatch.setattr(llm_analyzer, "OpenAICompatibleClient", UnlistedEmbedClient)

    analyzer = llm_analyzer.LLMAnalyzer()

    assert analyzer.embedding_model_name() == "embeddinggemma-2"
    assert analyzer.embed_text("I felt anxious.") == [0.5, 0.5]


def test_llm_analyzer_uses_separate_embedding_endpoint_and_prefix(monkeypatch):
    class SeparateEmbedClient(FakeOpenAICompatClient):
        def list_models(self):
            if self.base_url == "http://localhost:8081/v1":
                return ["embeddinggemma-2"]
            return ["qwen4-35b-a3b"]

    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.setenv("LLM_EMBED_BASE_URL", "http://localhost:8081/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen4-35b-a3b")
    monkeypatch.setenv("LLM_EMBED_MODEL", "embeddinggemma-2")
    monkeypatch.setattr(llm_analyzer, "OpenAICompatibleClient", SeparateEmbedClient)

    analyzer = llm_analyzer.LLMAnalyzer()

    assert analyzer.base_url == "http://localhost:8080/v1"
    assert analyzer.embed_base_url == "http://localhost:8081/v1"
    assert analyzer.model_name == "qwen4-35b-a3b"
    assert analyzer.embedding_model_name() == "embeddinggemma-2"
    assert analyzer.embed_text("I felt anxious.") == [0.5, 0.5]
    chat_client = analyzer.client
    embed_client = analyzer.embed_client
    assert chat_client is not embed_client
    assert chat_client.base_url == "http://localhost:8080/v1"
    assert embed_client.base_url == "http://localhost:8081/v1"
    assert embed_client.embed_calls == [
        {
            "model": "embeddinggemma-2",
            "input": "task: sentence similarity | query: I felt anxious.",
        }
    ]
    analyzer.analyze_entry("Today I felt anxious about work.")
    assert chat_client.chat_json_calls[0]["model"] == "qwen4-35b-a3b"
