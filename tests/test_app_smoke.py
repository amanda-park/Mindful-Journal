from datetime import datetime, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

import llm_analyzer
from llm_analyzer import (
    AnalysisResult,
    Emotion,
    Pattern,
    Reframe,
    Strength,
    WeeklyReview,
)
from memory import MemoryStore
from prompts import JOURNALING_PROMPTS

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
ENTRY = "Today I felt anxious about work, but I am proud of how I handled it."


class FakeAnalyzer:
    def __init__(self, model_name=None, tone=None, length=None):
        self.model_name = model_name or "gemma4:latest"
        self.tone = tone or "warm"
        self.length = length or "balanced"
        self.preferences = (self.tone, self.length)
        self.last_past_context = None
        self.last_review_entries = None

    def set_preferences(self, tone=None, length=None):
        if tone:
            self.tone = tone
        if length:
            self.length = length
        self.preferences = (self.tone, self.length)
        return self

    def get_available_models(self):
        return ["gemma4:latest", "qwen4:latest"]

    def embedding_model_name(self):
        return "nomic-embed-text:latest"

    def embed_text(self, text):
        return [1.0, 0.0]

    def generate_weekly_review(self, entries):
        self.last_review_entries = entries
        return WeeklyReview(
            themes=["Work confidence", "Small experiments"],
            observations="You kept showing up and testing small next steps.",
            bright_spots=["You asked for a smaller first step."],
            experiment="What would make next Monday 5% lighter?",
        )

    def analyze_entry(self, journal_entry, past_context=None):
        assert journal_entry
        self.last_past_context = past_context
        return AnalysisResult(
            summary="You sound stretched thin and quietly proud.",
            emotions=[Emotion(name="anxious", intensity=4, evidence="felt anxious")],
            patterns=[
                Pattern(
                    name="Catastrophizing",
                    evidence="everything will fall apart",
                    note="One hard moment is not the whole story.",
                )
            ],
            strengths=[Strength(name="Self-awareness", evidence="I noticed it")],
            reframes=[
                Reframe(
                    thought="I should never feel stressed",
                    alternative="Stress is information, not failure.",
                )
            ],
            questions=["What would you tell a friend?"],
            micro_practice="Take a five-minute walk.",
            risk_level="none",
        )

    def stream_conversation(self, conversation_history, user_question, response_style="reframe"):
        assert user_question
        yield "A supportive "
        yield "reply."

    def dive_question(self, journal_entry, turns=None):
        assert journal_entry
        turns = turns or []
        if not turns:
            return "What felt most at stake in that moment?"
        return "What would you want to remember next time?"

    def synthesize_reflection(self, journal_entry, turns=None):
        turns = turns or []
        answers = " ".join(turn.get("answer", "") for turn in turns)
        return f"I wrote: {journal_entry} I also noticed: {answers}".strip()


class UnavailableAnalyzer:
    def __init__(self, *args, **kwargs):
        raise Exception("Ollama is not running")


def all_markdown(at):
    return "\n".join(element.value for element in at.markdown)


def _seed_memory():
    store = MemoryStore()
    store.ensure_schema()
    now = datetime.now()
    store.save_entry(
        "Yesterday I felt anxious about a meeting.",
        prompt="What worried you?",
        analysis={
            "summary": "Anxious but capable.",
            "micro_practice": "Breathe before the meeting.",
            "risk_level": "none",
        },
        mood="Anxious",
        embedding=[1.0, 0.0],
        created_at=(now - timedelta(days=1)).isoformat(timespec="seconds"),
    )
    store.save_entry(
        "A calm walk helped me reset.",
        prompt="What helped?",
        analysis={
            "summary": "Calm and grounded.",
            "micro_practice": "Walk again tomorrow.",
            "risk_level": "none",
        },
        mood="Calm",
        embedding=[0.0, 1.0],
        created_at=(now - timedelta(days=2)).isoformat(timespec="seconds"),
    )
    return store


def test_app_renders_without_ollama(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", UnavailableAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert at.session_state["llm_available"] is False
    assert at.session_state["current_prompt"] in JOURNALING_PROMPTS
    markdown = all_markdown(at)
    assert "Mindful Journal" in markdown
    assert "Local AI unavailable" in markdown
    assert at.text_area[0].label == "Your reflection"


def test_app_saves_entry_without_ollama(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", UnavailableAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    at.text_area[0].input(ENTRY)
    next(button for button in at.button if button.label == "Reflect").click().run()

    assert not at.exception
    assert at.session_state["analysis_complete"] is True
    assert at.session_state["analysis_result"] is None
    messages = at.session_state["conversation_history"]
    assert messages[0] == {"type": "user_entry", "content": ENTRY}
    assert messages[1]["type"] == "analysis"
    assert "Connect local AI" in messages[1]["content"]
    assert "Your reflection is saved" in all_markdown(at)


def test_app_analyzes_entry_with_ollama(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert at.session_state["llm_available"] is True
    assert at.session_state["llm_analyzer"].model_name == "gemma4:latest"

    at.text_area[0].input(ENTRY)
    next(button for button in at.button if button.label == "Reflect").click().run()

    assert not at.exception
    result = at.session_state["analysis_result"]
    assert result["summary"] == "You sound stretched thin and quietly proud."
    markdown = all_markdown(at)
    assert "Catastrophizing" in markdown
    assert "Practice" in markdown
    assert "Take a five-minute walk." in markdown
    assert len(at.get("download_button")) >= 1


def test_app_streams_follow_up_conversation(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    at.text_area[0].input(ENTRY)
    next(button for button in at.button if button.label == "Reflect").click().run()
    style = next(radio for radio in at.radio if radio.label == "Response style")
    assert style.value == "reframe"

    at.text_area[0].input("What should I do next?")
    next(button for button in at.button if button.label == "Send").click().run()

    assert not at.exception
    messages = at.session_state["conversation_history"]
    assert messages[-2] == {"type": "user_question", "content": "What should I do next?"}
    assert messages[-1]["type"] == "ai_response"
    assert "A supportive reply." in messages[-1]["content"]
    assert "A supportive reply." in all_markdown(at)
    assert at.text_area[0].value == ""


def test_app_dive_deeper_dialogue_and_editable_synthesis(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    at.text_area[0].input(ENTRY)
    next(
        button for button in at.button if button.label == "Dive deeper"
    ).click().run()

    assert not at.exception
    assert at.session_state["pre_dialogue_active"] is True
    assert "What felt most at stake" in at.session_state["pre_dialogue_question"]
    markdown = all_markdown(at)
    assert "Dive deeper" in markdown
    assert "What felt most at stake in that moment?" in markdown

    answer = next(area for area in at.text_area if area.label == "Your answer")
    answer.input("I was afraid of looking unprepared.").run()
    next(button for button in at.button if button.label == "Send answer").click().run()
    at.run()

    assert not at.exception
    pairs = at.session_state["pre_dialogue_pairs"]
    assert pairs == [
        {
            "question": "What felt most at stake in that moment?",
            "answer": "I was afraid of looking unprepared.",
        }
    ]
    assert "What would you want to remember next time?" in (
        at.session_state["pre_dialogue_question"]
    )

    next(
        button
        for button in at.button
        if button.label == "Synthesize my entry" and not button.disabled
    ).click().run()
    at.run()
    assert not at.exception
    synthesis = at.session_state["pre_dialogue_synthesis"]
    assert synthesis.startswith("I wrote:")
    assert "afraid of looking unprepared" in synthesis

    editor = next(
        area for area in at.text_area if area.label == "Synthesized entry"
    )
    editor.input(synthesis + " Edited by me.").run()
    next(button for button in at.button if button.label == "Reflect on this").click().run()

    assert not at.exception
    assert at.session_state["analysis_complete"] is True
    assert at.session_state["pre_dialogue_active"] is False
    assert at.session_state["journal_entry"].endswith("Edited by me.")
    assert at.session_state["analysis_result"] is not None


def test_app_shows_crisis_resources(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    at.text_area[0].input("I don't want to live anymore and I feel so alone.")
    next(button for button in at.button if button.label == "Reflect").click().run()

    assert not at.exception
    assert at.session_state["crisis_triggered"] is True
    markdown = all_markdown(at)
    assert "You don't have to carry this alone" in markdown
    assert "988" in markdown
    assert "116 123" in markdown


def test_app_memory_saves_echoes_and_follows_up(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    monkeypatch.setenv("JOURNAL_MEMORY", "1")
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    mood_radio = next(
        radio for radio in at.radio if radio.label == "Mood"
    )
    mood_radio.set_value("Anxious").run()
    at.text_area[0].input(ENTRY)
    next(button for button in at.button if button.label == "Reflect").click().run()

    assert not at.exception
    store = MemoryStore()
    assert store.get_entry_count() == 1
    saved = store.get_entries()[0]
    assert saved["mood"] == "Anxious"
    assert saved["micro_practice"] == "Take a five-minute walk."

    next(button for button in at.button if button.label == "New page").click().run()
    assert not at.exception
    markdown = all_markdown(at)
    assert "Last session" in markdown
    assert "Take a five-minute walk." in markdown

    next(button for button in at.button if button.label == "It helped").click().run()
    assert not at.exception
    assert store.get_entries()[0]["practice_status"] == "done"
    assert "Good." in all_markdown(at)

    at.text_area[0].input(ENTRY)
    next(button for button in at.button if button.label == "Reflect").click().run()
    assert not at.exception
    assert store.get_entry_count() == 2
    assert "Related entries" in all_markdown(at)
    past_context = at.session_state["llm_analyzer"].last_past_context
    assert "They said it helped." in past_context
    assert "Possibly related past entries" in past_context


def test_app_past_pages_search_edit_export_and_delete(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    monkeypatch.setenv("JOURNAL_MEMORY", "1")
    store = _seed_memory()
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.get("download_button")) >= 2

    search = next(box for box in at.text_input if box.label == "Search saved pages")
    search.input("walk").run()
    assert not at.exception
    assert any("A calm walk helped me reset." in cap.value for cap in at.caption)
    assert len([button for button in at.button if button.label == "Open"]) == 1

    next(button for button in at.button if button.label == "Edit").click().run()
    assert not at.exception
    edit_area = next(area for area in at.text_area if area.label == "Edit page")
    edit_area.input("A calm walk helped me reset. Edited.").run()
    next(button for button in at.button if button.label == "Save changes").click().run()
    assert not at.exception
    assert any(
        entry["entry"] == "A calm walk helped me reset. Edited."
        for entry in store.get_entries()
    )

    next(button for button in at.button if button.label == "Delete").click().run()
    assert not at.exception
    assert any("Delete this page?" in warning.value for warning in at.warning)
    next(button for button in at.button if button.label == "Delete page").click().run()
    assert not at.exception
    assert store.get_entry_count() == 1
    assert not any(
        entry["entry"] == "A calm walk helped me reset. Edited."
        for entry in store.get_entries()
    )


def test_app_mood_trend_and_weekly_review(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    monkeypatch.setenv("JOURNAL_MEMORY", "1")
    _seed_memory()
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    markdown = all_markdown(at)
    assert "Mood trend" in markdown
    assert "Anxious" in markdown

    review_button = next(
        button for button in at.button if button.label == "Generate weekly reflection"
    )
    assert not review_button.disabled
    review_button.click().run()

    assert not at.exception
    assert at.session_state["weekly_review"] is not None
    assert len(at.session_state["llm_analyzer"].last_review_entries) == 2
    markdown = all_markdown(at)
    assert "This week" in markdown
    assert "You kept showing up" in markdown
    assert "Work confidence" in markdown
    assert "What would make next Monday 5% lighter?" in markdown


def test_app_delete_history_requires_confirmation(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    monkeypatch.setenv("JOURNAL_MEMORY", "1")
    store = _seed_memory()
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    next(button for button in at.button if button.label == "Delete local history").click().run()
    assert not at.exception
    assert store.get_entry_count() == 2
    assert any("cannot be undone" in warning.value for warning in at.warning)

    next(button for button in at.button if button.label == "Yes, delete").click().run()
    assert not at.exception
    assert store.get_entry_count() == 0


def test_app_memory_off_does_not_create_database(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    at.text_area[0].input(ENTRY)
    next(button for button in at.button if button.label == "Reflect").click().run()

    assert not at.exception
    assert at.session_state["analysis_result"] is not None
    assert not MemoryStore().exists()


def test_app_guided_thought_record_flow(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    format_radio = next(
        radio for radio in at.radio if radio.label == "Format"
    )
    format_radio.set_value("thought_record").run()

    assert not at.exception
    markdown = all_markdown(at)
    assert "Thought record" in markdown
    assert "Slow down a sticky thought." in markdown
    assert [area.label for area in at.text_area] == [
        "What happened?",
        "What went through your mind?",
        "What did you feel, in body and emotion?",
        "What supports this thought, and what doesn't?",
        "A more balanced way to see it",
    ]
    assert next(
        button for button in at.button if button.label == "Reflect"
    ).disabled

    at.text_area[0].input("My manager asked to move our 1:1.")
    at.text_area[1].input("She thinks I'm not handling my work.")
    at.text_area[4].input("She may just be reorganizing her calendar.")
    at.run()
    assert not at.exception

    submit = next(button for button in at.button if button.label == "Reflect")
    assert not submit.disabled
    submit.click().run()

    assert not at.exception
    assert at.session_state["analysis_result"] is not None
    assert at.session_state["entry_framework"] == "thought_record"
    entry = at.session_state["journal_entry"]
    assert entry.startswith("Thought record")
    assert "What happened?\nMy manager asked to move our 1:1." in entry
    assert "A more balanced way to see it\nShe may just be reorganizing" in entry
    markdown = all_markdown(at)
    assert "Reflection" in markdown
    assert "Thought record" in markdown
    past_context = at.session_state["llm_analyzer"].last_past_context
    assert "guided reflection format: Thought record" in past_context


def test_app_try_another_prompt_does_not_repeat(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    first = at.session_state["current_prompt"]
    assert first in JOURNALING_PROMPTS
    next(button for button in at.button if button.label == "New prompt").click().run()

    assert not at.exception
    second = at.session_state["current_prompt"]
    assert second in JOURNALING_PROMPTS
    assert second != first


def test_app_immunity_to_change_guided_flow(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    format_radio = next(radio for radio in at.radio if radio.label == "Format")
    format_radio.set_value("immunity_to_change").run()
    assert not at.exception
    assert "Immunity to change" in all_markdown(at)
    assert [area.label for area in at.text_area] == [
        "What do you want to get better at?",
        "What do you do instead?",
        "What might you be protecting by keeping things as they are?",
        "What big assumption holds that commitment in place?",
        "One small test of that assumption",
    ]

    at.text_area[0].input("I want to speak up in meetings.")
    at.text_area[1].input("I stay quiet and rewrite my notes.")
    at.text_area[4].input("Ask one question in Monday standup.")
    at.run()
    submit = next(button for button in at.button if button.label == "Reflect")
    assert not submit.disabled
    submit.click().run()

    assert not at.exception
    assert at.session_state["entry_framework"] == "immunity_to_change"
    entry = at.session_state["journal_entry"]
    assert entry.startswith("Immunity to change")
    assert "One small test of that assumption\nAsk one question" in entry
    assert "guided reflection format: Immunity to change" in (
        at.session_state["llm_analyzer"].last_past_context
    )


def test_app_companion_voice_preferences_apply(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert at.session_state["tone_preference"] == "warm"
    assert at.session_state["length_preference"] == "balanced"

    tone = next(box for box in at.selectbox if box.label == "Tone")
    tone.set_value("direct").run()
    length = next(box for box in at.selectbox if box.label == "Response length")
    length.set_value("brief").run()

    assert not at.exception
    assert at.session_state["tone_preference"] == "direct"
    assert at.session_state["length_preference"] == "brief"
    assert at.session_state["llm_analyzer"].preferences == ("direct", "brief")


def test_app_loads_past_page_from_memory(monkeypatch):
    monkeypatch.setattr(llm_analyzer, "LLMAnalyzer", FakeAnalyzer)
    monkeypatch.setenv("JOURNAL_MEMORY", "1")
    store = _seed_memory()
    store.save_entry(
        "A saved page about a hard morning.",
        prompt="What worried you?",
        analysis={
            "summary": "A hard morning, written plainly.",
            "narrative": "This morning felt heavy, and writing it down helped.",
            "emotions": [],
            "patterns": [],
            "strengths": [],
            "reframes": [],
            "questions": [],
            "micro_practice": "Take a short walk.",
            "development": {
                "subject": "Inside the heavy morning.",
                "object": "Able to describe it plainly.",
                "growing_edge": "Let one person hear about it.",
                "question": "What would a wider view ask?",
            },
            "risk_level": "none",
            "risk_notes": "",
        },
        mood="Heavy",
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert any(expander.label == "Past pages" for expander in at.expander)

    open_button = next(button for button in at.button if button.label == "Open")
    open_button.click().run()

    assert not at.exception
    assert at.session_state["journal_entry"] == "A saved page about a hard morning."
    assert at.session_state["analysis_complete"] is True
    assert at.session_state["analysis_result"]["narrative"].startswith("This morning")
    markdown = all_markdown(at)
    assert "In your words" in markdown
    assert "This morning felt heavy" in markdown
    assert "Wider view" in markdown
    assert "Let one person hear about it." in markdown
