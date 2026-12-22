from pathlib import Path

from ui import (
    offline_notice_html,
    render_analysis_html,
    render_weekly_review_html,
)

ROOT = Path(__file__).resolve().parents[1]
COPY_FILES = (
    "app.py",
    "frameworks.py",
    "prompts.py",
    "llm_analyzer.py",
    "README.md",
)

SAMPLE = {
    "summary": "A steady entry about a hard morning.",
    "emotions": [{"name": "anxious", "intensity": 3, "evidence": "tight chest"}],
    "patterns": [
        {"name": "Mind reading", "evidence": "she thinks I failed", "note": "A guess."}
    ],
    "strengths": [{"name": "Honesty", "evidence": "I said it plainly"}],
    "reframes": [{"thought": "I failed", "alternative": "It was one rough call."}],
    "questions": ["What would you tell a friend?"],
    "micro_practice": "Take a short walk.",
    "risk_level": "none",
}

REVIEW = {
    "themes": ["Work confidence"],
    "observations": "You kept showing up and trying small steps.",
    "bright_spots": ["You asked for a smaller first step."],
    "experiment": "What would make Monday lighter?",
}


def test_user_facing_copy_avoids_softener_tics():
    for name in COPY_FILES:
        text = (ROOT / name).read_text(encoding="utf-8").lower()
        assert "gentl" not in text, f"{name} contains softener language"


def test_rendered_copy_avoids_softener_tics():
    rendered = (
        render_analysis_html(SAMPLE)
        + render_weekly_review_html(REVIEW)
        + offline_notice_html()
    ).lower()
    assert "gentl" not in rendered
