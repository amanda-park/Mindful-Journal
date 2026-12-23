"""
Local model endpoint configuration and OpenAI-compatible client.

Mindful Journal talks to local model servers only. Ollama uses its native
client; other local runtimes (LM Studio, llama.cpp server, vLLM, LocalAI, Jan)
expose an OpenAI-compatible HTTP API under /v1.
"""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BACKEND_LABELS = {
    "ollama": "Ollama",
    "openai": "OpenAI-compatible",
}

_OPENAI_ALIASES = {
    "openai",
    "openai-compatible",
    "openai_compatible",
    "lmstudio",
    "lm-studio",
    "lms",
    "llamacpp",
    "llama.cpp",
    "llama-server",
    "vllm",
    "localai",
    "jan",
}

DEFAULT_OPENAI_BASE_URL = "http://localhost:1234/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


class LocalEndpointError(RuntimeError):
    """Raised when a local model endpoint fails."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def resolve_backend_name(backend=None):
    """Return the normalized backend name: 'ollama' or 'openai'."""
    raw = (backend or os.getenv("LLM_BACKEND") or "ollama").strip().lower()
    if raw in ("", "ollama"):
        return "ollama"
    if raw in _OPENAI_ALIASES:
        return "openai"
    raise ValueError(
        f"Unknown LLM_BACKEND {raw!r}. Use 'ollama' or 'openai' "
        "(OpenAI-compatible local server)."
    )


def resolve_base_url(backend, base_url=None):
    """Return the base URL for the selected backend."""
    if backend == "openai":
        configured = (
            base_url
            or os.getenv("LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_OPENAI_BASE_URL
        )
        return configured.rstrip("/")
    configured = base_url or os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_BASE_URL
    if not configured.startswith(("http://", "https://")):
        configured = f"http://{configured}"
    return configured.rstrip("/")


def resolve_embed_base_url(backend, base_url=None, embed_base_url=None):
    """Return the base URL for embeddings, falling back to the chat server."""
    if backend != "openai":
        return base_url
    configured = (
        embed_base_url
        or os.getenv("LLM_EMBED_BASE_URL")
        or os.getenv("OPENAI_EMBED_BASE_URL")
        or base_url
    )
    return configured.rstrip("/")


def resolve_timeout():
    raw = os.getenv("LLM_TIMEOUT", "180")
    try:
        return max(5.0, float(raw))
    except (TypeError, ValueError):
        return 180.0


class OpenAICompatibleClient:
    """Minimal client for OpenAI-compatible local model servers."""

    def __init__(self, base_url=None, api_key=None, timeout=None):
        self.base_url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self.api_key = api_key
        self.timeout = timeout if timeout is not None else resolve_timeout()

    def _headers(self):
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(self, path, payload=None, method="GET", stream=False):
        url = f"{self.base_url}{path}"
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
        request = Request(url, data=data, headers=self._headers(), method=method)
        try:
            response = urlopen(request, timeout=self.timeout)
        except HTTPError as error:
            detail = ""
            try:
                detail = error.read().decode("utf-8", errors="replace")[:400].strip()
            except Exception:
                detail = ""
            message = f"HTTP {error.code} from {url}"
            if detail:
                message += f": {detail}"
            raise LocalEndpointError(message, status=error.code) from error
        except URLError as error:
            reason = getattr(error, "reason", error)
            raise ConnectionError(f"Could not reach {url}: {reason}") from error
        except OSError as error:
            raise ConnectionError(f"Could not reach {url}: {error}") from error
        return response

    @staticmethod
    def _read_json(response):
        try:
            raw = response.read()
        finally:
            close = getattr(response, "close", None)
            if close:
                close()
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        if not text.strip():
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            raise LocalEndpointError(
                f"Server returned invalid JSON: {text[:200]}"
            ) from error

    def list_models(self):
        response = self._request("/models")
        payload = self._read_json(response)
        models = payload.get("data") if isinstance(payload, dict) else None
        if models is None and isinstance(payload, dict):
            models = payload.get("models")
        names = []
        for item in models or []:
            if isinstance(item, dict):
                name = item.get("id") or item.get("name") or item.get("model")
            else:
                name = getattr(item, "id", None) or getattr(item, "name", None)
            if name:
                names.append(str(name))
        return names

    @staticmethod
    def _message_content(payload):
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not choices:
            return ""
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") or first.get("delta") or {}
        if not isinstance(message, dict):
            return ""
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict):
                    parts.append(str(part.get("text") or ""))
                else:
                    parts.append(str(part))
            return "".join(parts)
        return content or ""

    def _chat_payload(self, model, messages, options=None, stream=False, schema=None, label=None):
        payload = {"model": model, "messages": messages}
        if options:
            for key in ("temperature", "top_p", "max_tokens", "seed"):
                if key in options and options[key] is not None:
                    payload[key] = options[key]
        if stream:
            payload["stream"] = True
        if schema is not None:
            name = "".join(
                character if character.isalnum() or character in "_-" else "_"
                for character in (label or "result")
            ).strip("_") or "result"
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": name[:64],
                    "schema": schema,
                    "strict": True,
                },
            }
        return payload

    def chat_json(self, model, messages, schema, label="result", options=None):
        """Return text content constrained to a JSON schema when supported."""
        if schema is not None:
            schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
            guided = [dict(message) for message in messages]
            if guided and guided[0].get("role") == "system":
                guided[0]["content"] = (
                    f"{guided[0].get('content', '')}\n\n"
                    "Return only JSON that matches this JSON schema:\n"
                    f"{schema_text}"
                )
            else:
                guided.insert(
                    0,
                    {
                        "role": "system",
                        "content": (
                            "Return only JSON that matches this JSON schema:\n"
                            f"{schema_text}"
                        ),
                    },
                )
            messages = guided

        attempts = []
        if schema is not None:
            attempts.append({"schema": schema, "label": label})
            attempts.append({"schema": None, "label": label, "object_format": True})
        attempts.append({"schema": None, "label": label})

        last_error = None
        for attempt in attempts:
            payload = self._chat_payload(
                model,
                messages,
                options=options,
                schema=attempt.get("schema"),
                label=attempt.get("label"),
            )
            if attempt.get("object_format"):
                payload["response_format"] = {"type": "json_object"}
            try:
                response = self._request("/chat/completions", payload=payload, method="POST")
                data = self._read_json(response)
                content = self._message_content(data)
                if content:
                    return content
                last_error = LocalEndpointError("Server returned an empty reply.")
            except LocalEndpointError as error:
                last_error = error
                if error.status not in (400, 404, 409, 415, 422):
                    raise
            except Exception as error:  # noqa: BLE001 - keep the clearest error
                last_error = error
        raise last_error or LocalEndpointError("No reply from the local model server.")

    def chat_text(self, model, messages, options=None):
        payload = self._chat_payload(model, messages, options=options)
        response = self._request("/chat/completions", payload=payload, method="POST")
        data = self._read_json(response)
        return self._message_content(data)

    def stream_chat(self, model, messages, options=None):
        payload = self._chat_payload(model, messages, options=options, stream=True)
        response = self._request("/chat/completions", payload=payload, method="POST")
        try:
            headers = getattr(response, "headers", None)
            content_type = ""
            if headers is not None and hasattr(headers, "get_content_type"):
                content_type = headers.get_content_type()
            elif headers is not None:
                content_type = str(headers.get("Content-Type", "")).lower()

            if content_type and "event-stream" not in content_type and "json" in content_type:
                raw = response.read()
                text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    data = {}
                content = self._message_content(data)
                if content:
                    yield content
                return

            for raw_line in response:
                line = (
                    raw_line.decode("utf-8", errors="replace")
                    if isinstance(raw_line, bytes)
                    else raw_line
                )
                line = line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("event:") or line.startswith("id:"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_text = line[5:].strip()
                if data_text == "[DONE]":
                    break
                try:
                    data = json.loads(data_text)
                except json.JSONDecodeError:
                    continue
                content = self._message_content(data)
                if content:
                    yield content
        finally:
            close = getattr(response, "close", None)
            if close:
                close()

    def embed(self, model=None, input=None):  # noqa: A002 - match Ollama client signature
        payload = {"model": model, "input": input}
        response = self._request("/embeddings", payload=payload, method="POST")
        data = self._read_json(response)
        if isinstance(data, dict):
            entries = data.get("data")
            if entries and isinstance(entries, list):
                first = entries[0]
                vector = first.get("embedding") if isinstance(first, dict) else None
                if vector is not None:
                    return {"embeddings": [vector]}
            embeddings = data.get("embeddings")
            if embeddings:
                return {"embeddings": embeddings}
        raise LocalEndpointError("Embedding endpoint returned no vector.")
