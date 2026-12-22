from ui import (
    analysis_tab_sections,
    crisis_html,
    get_css,
    prompt_card_html,
    render_analysis_html,
    render_development_html,
    render_narrative_html,
)

SAMPLE = {
    "summary": "A <script>alert('x')</script> summary.",
    "emotions": [
        {"name": "anxious", "intensity": 4, "evidence": "<b>tight chest</b>"},
    ],
    "patterns": [
        {
            "name": "Catastrophizing",
            "evidence": "<img src=x onerror=alert(1)>",
            "note": "One moment is not the whole story.",
        }
    ],
    "strengths": [{"name": "Awareness", "evidence": "I noticed it"}],
    "reframes": [
        {"thought": "I should not feel this", "alternative": "Feelings are information."}
    ],
    "questions": ["What would you tell a friend?"],
    "micro_practice": "Take a short walk.",
    "risk_level": "none",
    "risk_notes": "",
}


def test_analysis_html_escapes_model_output():
    rendered = render_analysis_html(SAMPLE)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "<img" not in rendered
    assert "&lt;b&gt;tight chest&lt;/b&gt;" in rendered
    assert "Catastrophizing" in rendered
    assert "one small practice" not in rendered
    assert "Practice" in rendered


def test_prompt_card_escapes_prompt():
    rendered = prompt_card_html("<script>alert(1)</script>", "Today")
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_narrative_and_development_escape_model_output():
    result = {
        **SAMPLE,
        "narrative": "In <b>my own</b> words <script>x</script>.",
        "development": {
            "subject": "I feel <img src=x onerror=alert(1)> inside this story.",
            "object": "I can see the <em>whole day</em>.",
            "growing_edge": "Take one slightly wider view.",
            "question": "What would <script>alert(1)</script> ask?",
        },
    }
    narrative = render_narrative_html(result)
    assert "<script>" not in narrative
    assert "<b>" not in narrative
    assert "In your words" in narrative
    assert "&lt;script&gt;" in narrative

    development = render_development_html(result)
    assert "<img" not in development
    assert "<script>" not in development
    assert "Wider view" in development
    assert "Growing edge" in development
    assert "&lt;em&gt;whole day&lt;/em&gt;" in development

    sections = dict(analysis_tab_sections(result))
    assert "Wider view" in sections
    assert "Growing edge" in sections["Wider view"]


def test_crisis_html_contains_resources():
    rendered = crisis_html()
    assert "You don't have to carry this alone" in rendered
    assert "988" in rendered
    assert "116 123" in rendered
    assert "findahelpline.com" in rendered


def test_css_supports_dusk_mode():
    day_css = get_css(False)
    dusk_css = get_css(True)
    assert "#f6f1e7" in day_css.lower()
    assert "#1e1d1b" in dusk_css.lower()
    assert len(dusk_css) > len(day_css)
