from types import SimpleNamespace

import pytest

import llm_analyzer
from llm_analyzer import (
    DEFAULT_MODEL,
    AnalysisResult,
    DevelopmentalLens,
    Emotion,
    LLMAnalyzer,
    Pattern,
    Reframe,
    Strength,
    WeeklyReview,
    analysis_to_markdown,
)

SAMPLE_ANALYSIS = AnalysisResult(
    summary="You sound stretched thin and quietly proud.",
    emotions=[
        Emotion(name="anxious", intensity=4, evidence="My chest was tight"),
        Emotion(name="proud", intensity=3, evidence="I handled it okay"),
    ],
    patterns=[
        Pattern(
            name="Catastrophizing",
            evidence="everything will fall apart",
            note="One hard moment is not the whole story.",
        )
    ],
    strengths=[Strength(name="Self-awareness", evidence="I noticed I was spiraling")],
    reframes=[
        Reframe(
            thought="I should never feel stressed",
            alternative="Feeling stressed is information, not failure.",
        )
    ],
    questions=["What would you tell a friend who had this day?"],
    micro_practice="Take a five-minute walk before tomorrow's check-in.",
    risk_level="none",
)
SAMPLE_JSON = SAMPLE_ANALYSIS.model_dump_json()


class FakeClient:
    def __init__(
        self,
        models=None,
        chat_response=SAMPLE_JSON,
        stream_chunks=None,
        embed_response=None,
    ):
        self.models = models if models is not None else []
        self.chat_response = chat_response
        self.stream_chunks = stream_chunks or []
        self.embed_response = embed_response or {"embeddings": [[0.25, 0.75]]}
        self.chat_calls = []
        self.embed_calls = []

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=name) for name in self.models])

    def chat(self, **kwargs):
        self.chat_calls.append(kwargs)
        if kwargs.get("stream"):
            return [{"message": {"content": chunk}} for chunk in self.stream_chunks]
        return {"message": {"content": self.chat_response}}

    def embed(self, **kwargs):
        self.embed_calls.append(kwargs)
        return self.embed_response


def patch_client(monkeypatch, client):
    monkeypatch.setattr(llm_analyzer.ollama, "Client", lambda *args, **kwargs: client)
    return client


def test_default_model_is_modern(monkeypatch):
    client = patch_client(monkeypatch, FakeClient(models=[DEFAULT_MODEL]))
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    analyzer = LLMAnalyzer()
    assert analyzer.model_name == DEFAULT_MODEL
    assert DEFAULT_MODEL.startswith(("gemma", "qwen"))
    assert client.models == [DEFAULT_MODEL]


def test_uses_configured_model_when_available(monkeypatch):
    patch_client(monkeypatch, FakeClient(models=["gemma3:4b", "qwen3:4b"]))
    analyzer = LLMAnalyzer("qwen3:4b")
    assert analyzer.model_name == "qwen3:4b"


def test_uses_env_var_model(monkeypatch):
    patch_client(monkeypatch, FakeClient(models=["gemma3:4b", "qwen3:4b"]))
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b")
    analyzer = LLMAnalyzer()
    assert analyzer.model_name == "qwen3:4b"


def test_falls_back_to_installed_model(monkeypatch):
    patch_client(
        monkeypatch, FakeClient(models=["llama3.2:latest", "qwen4:latest"])
    )
    analyzer = LLMAnalyzer("gemma3:4b")
    assert analyzer.model_name == "qwen4:latest"


def test_resolves_latest_tag(monkeypatch):
    patch_client(monkeypatch, FakeClient(models=["gemma3:4b", "gemma3:latest"]))
    analyzer = LLMAnalyzer("gemma3")
    assert analyzer.model_name == "gemma3:latest"


def test_raises_when_no_models(monkeypatch):
    patch_client(monkeypatch, FakeClient(models=[]))
    with pytest.raises(Exception, match="No models available"):
        LLMAnalyzer()


def test_raises_when_ollama_unreachable(monkeypatch):
    class BrokenClient:
        def list(self):
            raise ConnectionError("connection refused")

    patch_client(monkeypatch, BrokenClient())
    with pytest.raises(Exception, match="Failed to connect to Ollama"):
        LLMAnalyzer()


def test_analyze_entry_returns_structured_result(monkeypatch):
    client = patch_client(
        monkeypatch, FakeClient(models=["gemma3:4b"], chat_response=SAMPLE_JSON)
    )
    analyzer = LLMAnalyzer()
    result = analyzer.analyze_entry("Today I felt anxious.")
    assert isinstance(result, AnalysisResult)
    assert result.summary == SAMPLE_ANALYSIS.summary
    assert result.emotions[0].name == "anxious"

    call = client.chat_calls[0]
    assert call["model"] == "gemma3:4b"
    assert call["format"]["type"] == "object"
    assert "Today I felt anxious." in call["messages"][1]["content"]


def test_analyze_entry_accepts_fenced_json(monkeypatch):
    fenced = f"```json\n{SAMPLE_JSON}\n```"
    patch_client(monkeypatch, FakeClient(models=["gemma3:4b"], chat_response=fenced))
    analyzer = LLMAnalyzer()
    result = analyzer.analyze_entry("A calm day.")
    assert result.micro_practice == SAMPLE_ANALYSIS.micro_practice


def test_analyze_entry_rejects_invalid_json(monkeypatch):
    patch_client(
        monkeypatch, FakeClient(models=["gemma3:4b"], chat_response="not json at all")
    )
    analyzer = LLMAnalyzer()
    with pytest.raises(Exception, match="Error analyzing entry"):
        analyzer.analyze_entry("Today was okay.")


def test_analyze_entry_crisis_language_overrides_risk(monkeypatch):
    patch_client(
        monkeypatch, FakeClient(models=["gemma3:4b"], chat_response=SAMPLE_JSON)
    )
    analyzer = LLMAnalyzer()
    result = analyzer.analyze_entry("I don't want to live anymore.")
    assert result.risk_level == "high"
    assert result.risk_notes


def test_continue_conversation_builds_proper_roles(monkeypatch):
    client = patch_client(
        monkeypatch, FakeClient(models=["gemma3:4b"], chat_response="reply")
    )
    analyzer = LLMAnalyzer()
    history = [
        {"type": "user_entry", "content": "entry text"},
        {"type": "analysis", "content": "analysis text"},
        {"type": "user_question", "content": "first question"},
        {"type": "ai_response", "content": "first answer"},
    ]
    result = analyzer.continue_conversation(
        history, "What should I do next?", response_style="practical"
    )
    assert result == "reply"
    messages = client.chat_calls[0]["messages"]
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert "one or two concrete" in messages[0]["content"]
    assert "entry text" in messages[1]["content"]
    assert "analysis text" in messages[2]["content"]
    assert messages[-1]["content"] == "What should I do next?"


def test_stream_conversation_yields_chunks(monkeypatch):
    client = patch_client(
        monkeypatch,
        FakeClient(models=["gemma3:4b"], stream_chunks=["Hel", "lo ", "there"]),
    )
    analyzer = LLMAnalyzer()
    chunks = list(analyzer.stream_conversation([], "A question", response_style="listen"))
    assert chunks == ["Hel", "lo ", "there"]
    assert client.chat_calls[0]["stream"] is True
    assert "attentive listener" in client.chat_calls[0]["messages"][0]["content"]


def test_dive_question_returns_one_plain_question(monkeypatch):
    client = patch_client(
        monkeypatch,
        FakeClient(
            models=["gemma3:4b"],
            chat_response="What felt most at stake in that moment?",
        ),
    )
    analyzer = LLMAnalyzer()
    question = analyzer.dive_question(
        "I froze during standup.",
        [{"question": "First question?", "answer": "I was afraid of looking bad."}],
    )
    assert question == "What felt most at stake in that moment?"
    call = client.chat_calls[0]
    assert "format" not in call
    assert "exactly one" in call["messages"][0]["content"]
    assert "I froze during standup." in call["messages"][1]["content"]
    assert "Q1: First question?" in call["messages"][1]["content"]
    assert "A1: I was afraid of looking bad." in call["messages"][1]["content"]


def test_synthesize_reflection_strips_fences_and_uses_preferences(monkeypatch):
    client = patch_client(
        monkeypatch,
        FakeClient(
            models=["gemma3:4b"],
            chat_response="```text\nI spoke up and noticed I was afraid.\n```",
        ),
    )
    analyzer = LLMAnalyzer(tone="curious", length="brief")
    synthesis = analyzer.synthesize_reflection(
        "I froze during standup.",
        [{"question": "What are you afraid of?", "answer": "Looking unprepared."}],
    )
    assert synthesis == "I spoke up and noticed I was afraid."
    call = client.chat_calls[0]
    assert "first-person" in call["messages"][0]["content"]
    assert "question-led" in call["messages"][0]["content"]
    assert "compact" in call["messages"][0]["content"]
    assert "Looking unprepared." in call["messages"][1]["content"]


def test_dive_methods_reject_empty_model_reply(monkeypatch):
    patch_client(monkeypatch, FakeClient(models=["gemma3:4b"], chat_response="   "))
    analyzer = LLMAnalyzer()
    with pytest.raises(Exception, match="empty follow-up question"):
        analyzer.dive_question("A hard day.")
    with pytest.raises(Exception, match="empty synthesized entry"):
        analyzer.synthesize_reflection("A hard day.", [])


def test_entry_record_to_markdown_includes_reflection_and_practice():
    from llm_analyzer import entry_record_to_markdown

    record = {
        "created_at": "2026-12-18T09:00:00",
        "prompt": "What worried you?",
        "mood": "Anxious",
        "entry": "I felt anxious before the meeting.",
        "analysis_json": SAMPLE_ANALYSIS.model_dump_json(),
        "practice_status": "done",
    }
    text = entry_record_to_markdown(record)
    assert text.startswith("# Mindful Journal")
    assert "**Date:** 2026-12-18T09:00:00" in text
    assert "**Mood:** Anxious" in text
    assert "**Prompt:** What worried you?" in text
    assert "## Entry" in text
    assert "## Reflection" in text
    assert "### Summary" in text
    assert "### Practice" in text
    assert "**Practice follow-up:** done" in text

    fallback = entry_record_to_markdown(
        {
            "entry": "Just a page.",
            "summary": "A saved summary.",
            "micro_practice": "Breathe once.",
        }
    )
    assert "A saved summary." in fallback
    no_analysis = entry_record_to_markdown(
        {"entry": "Just a page.", "micro_practice": "Breathe once."}
    )
    assert "## Practice" in no_analysis
    assert "Breathe once." in no_analysis


def test_get_available_models_supports_dict_responses(monkeypatch):
    client = patch_client(monkeypatch, FakeClient(models=["gemma3:4b"]))
    analyzer = LLMAnalyzer("gemma3:4b")
    monkeypatch.setattr(client, "list", lambda: {"models": [{"model": "qwen4:latest"}]})
    assert analyzer.get_available_models() == ["qwen4:latest"]


def test_analysis_to_markdown_contains_sections():
    text = analysis_to_markdown(SAMPLE_ANALYSIS)
    assert "### Summary" in text
    assert "Catastrophizing" in text
    assert "### Practice" in text


def test_dive_deeper_response_style_is_available():
    assert "dive" in llm_analyzer.RESPONSE_STYLES
    instruction = llm_analyzer.RESPONSE_STYLES["dive"]
    assert "Socratic" in instruction
    assert "one focused question" in instruction


def test_voice_preferences_default_and_env_overrides(monkeypatch):
    client = patch_client(
        monkeypatch, FakeClient(models=["gemma3:4b"], chat_response=SAMPLE_JSON)
    )
    analyzer = LLMAnalyzer()
    assert (analyzer.tone, analyzer.length) == ("warm", "balanced")
    analyzer.analyze_entry("Today was heavy.")
    system = client.chat_calls[0]["messages"][0]["content"]
    assert "Voice preference:" in system
    assert "warm, encouraging" in system
    assert "Length preference:" in system
    assert "balanced" in system

    monkeypatch.setenv("JOURNAL_TONE", "direct")
    monkeypatch.setenv("JOURNAL_LENGTH", "brief")
    analyzer = LLMAnalyzer()
    assert (analyzer.tone, analyzer.length) == ("direct", "brief")
    analyzer.analyze_entry("Today was heavy.")
    system = client.chat_calls[-1]["messages"][0]["content"]
    assert "direct and plain-spoken" in system
    assert "compact" in system

    analyzer.set_preferences("curious", "detailed")
    assert (analyzer.tone, analyzer.length) == ("curious", "detailed")
    assert analyzer.tone == "curious"
    analyzer.set_preferences("unknown", "unknown")
    assert (analyzer.tone, analyzer.length) == ("warm", "balanced")

    monkeypatch.setenv("JOURNAL_TONE", "unrecognized")
    monkeypatch.setenv("JOURNAL_LENGTH", "enormous")
    analyzer = LLMAnalyzer()
    assert (analyzer.tone, analyzer.length) == ("warm", "balanced")


def test_voice_preferences_shape_conversation_system_prompt(monkeypatch):
    client = patch_client(
        monkeypatch,
        FakeClient(models=["gemma3:4b"], stream_chunks=["A reply."]),
    )
    analyzer = LLMAnalyzer(tone="practical", length="brief")
    chunks = list(
        analyzer.stream_conversation([], "What next?", response_style="dive")
    )
    assert chunks == ["A reply."]
    system = client.chat_calls[0]["messages"][0]["content"]
    assert "grounded and practical" in system
    assert "compact" in system
    assert "Socratic" in system


def test_analysis_schema_includes_narrative_and_development():
    schema = AnalysisResult.model_json_schema()
    assert "narrative" in schema["properties"]
    assert "development" in schema["properties"]
    development_props = schema["$defs"]["DevelopmentalLens"]["properties"]
    assert {"subject", "object", "growing_edge", "question"} <= set(development_props)

    analysis = SAMPLE_ANALYSIS.model_copy(
        update={
            "narrative": "I noticed how stretched I felt today.",
            "development": DevelopmentalLens(
                subject="I am inside the worry about work.",
                object="I can see that I handled it.",
                growing_edge="Name what I need before the next meeting.",
                question="What would a wider view ask of me?",
            ),
        }
    )
    text = analysis_to_markdown(analysis)
    assert "### Narrative" in text
    assert "I noticed how stretched I felt today." in text
    assert "### Wider view" in text
    assert "Growing edge" in text


def test_analyze_entry_includes_past_context(monkeypatch):
    client = patch_client(
        monkeypatch, FakeClient(models=["gemma3:4b"], chat_response=SAMPLE_JSON)
    )
    analyzer = LLMAnalyzer()
    analyzer.analyze_entry(
        "Today I felt anxious.",
        past_context="Last time you tried a five-minute walk.",
    )
    user_prompt = client.chat_calls[0]["messages"][1]["content"]
    assert "Earlier context for continuity" in user_prompt
    assert "Last time you tried a five-minute walk." in user_prompt


def test_embed_text_uses_installed_embedding_model(monkeypatch):
    client = patch_client(
        monkeypatch,
        FakeClient(
            models=["gemma3:4b", "nomic-embed-text:latest"],
            chat_response=SAMPLE_JSON,
            embed_response={"embeddings": [[0.25, 0.75]]},
        ),
    )
    analyzer = LLMAnalyzer()
    assert analyzer.embedding_model_name() == "nomic-embed-text:latest"
    assert analyzer.embed_text("hello") == [0.25, 0.75]
    assert client.embed_calls[0]["model"] == "nomic-embed-text:latest"
    assert client.embed_calls[0]["input"] == "hello"


def test_embed_text_returns_none_without_embedding_model(monkeypatch):
    client = patch_client(
        monkeypatch, FakeClient(models=["gemma3:4b"], chat_response=SAMPLE_JSON)
    )
    analyzer = LLMAnalyzer()
    assert analyzer.embedding_model_name() is None
    assert analyzer.embed_text("hello") is None
    assert client.embed_calls == []


def test_generate_weekly_review_returns_structured_model(monkeypatch):
    review = WeeklyReview(
        themes=["Work confidence", "Small experiments"],
        observations="You kept showing up and testing small next steps.",
        bright_spots=["You asked for a smaller first step."],
        experiment="What would make next Monday 5% lighter?",
    )
    client = patch_client(
        monkeypatch,
        FakeClient(models=["gemma3:4b"], chat_response=review.model_dump_json()),
    )
    analyzer = LLMAnalyzer()
    entries = [
        {
            "created_at": "2026-12-18T09:00:00",
            "prompt": "What challenged you?",
            "entry": "I felt anxious before my 1:1.",
            "mood": "Anxious",
            "summary": "Anxious and proud.",
            "micro_practice": "Write down one outcome.",
            "practice_status": "done",
        }
    ]
    result = analyzer.generate_weekly_review(entries)
    assert isinstance(result, WeeklyReview)
    assert result.themes == review.themes
    call = client.chat_calls[0]
    assert call["format"]["type"] == "object"
    prompt = call["messages"][1]["content"]
    assert "2026-12-18" in prompt
    assert "Mood check-in: Anxious" in prompt
    assert "Practice follow-up: done" in prompt


def test_generate_weekly_review_requires_entries(monkeypatch):
    patch_client(monkeypatch, FakeClient(models=["gemma3:4b"]))
    analyzer = LLMAnalyzer()
    with pytest.raises(Exception, match="No entries available"):
        analyzer.generate_weekly_review([])
