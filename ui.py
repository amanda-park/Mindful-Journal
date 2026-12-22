"""
Composite fonts and UI helpers for Mindful Journal.

Render controlled HTML with escaped model/user content so journal entries and
LLM output can be styled as cards without allowing raw HTML through.
"""

import base64
import html
from datetime import datetime
from functools import lru_cache
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
STYLE_PATH = ASSETS_DIR / "style.css"

DUSK_VARS = """
:root {
  --paper: #1E1D1B;
  --paper-2: #262421;
  --ink: #ECE6DA;
  --muted: #A8A195;
  --sage: #8FA08B;
  --sage-ink: #9FB39A;
  --sage-strong: #8FA08B;
  --on-sage: #1E1D1B;
  --clay: #D08D6C;
  --clay-ink: #D08D6C;
  --clay-strong: #D08D6C;
  --on-clay: #1E1D1B;
  --gold: #D8B56A;
  --line: rgba(236, 230, 218, 0.14);
  --card: rgba(38, 36, 33, 0.78);
  --card-strong: rgba(45, 42, 38, 0.92);
  --chip: rgba(236, 230, 218, 0.07);
  --shadow: 0 18px 40px -28px rgba(0, 0, 0, 0.7);
}
"""


def esc(value) -> str:
    return html.escape(str(value or ""), quote=True)


def _font_face(family: str, filename: str, weight: str) -> str:
    path = FONTS_DIR / filename
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f"@font-face{{font-family:'{family}';"
        f"src:url(data:font/woff2;base64,{data}) format('woff2');"
        f"font-weight:{weight};font-style:normal;font-display:swap;}}"
    )


@lru_cache(maxsize=2)
def get_css(dusk: bool = False) -> str:
    fonts = "".join(
        [
            _font_face("Fraunces", "fraunces-latin.woff2", "400 700"),
            _font_face("Karla", "karla-latin.woff2", "400 700"),
            _font_face("Literata", "literata-latin.woff2", "400 600"),
        ]
    )
    base = STYLE_PATH.read_text(encoding="utf-8")
    return fonts + base + (DUSK_VARS if dusk else "")


def wordmark_html() -> str:
    svg = (
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
        '<path d="M5 19c0-8 6-14 14-14 0 8-6 14-14 14Z" stroke="currentColor" '
        'stroke-width="1.5" stroke-linejoin="round"/>'
        '<path d="M5 19c3-5 7-9 12-12" stroke="currentColor" stroke-width="1.5" '
        'stroke-linecap="round"/>'
        "</svg>"
    )
    return (
        '<div class="mj-brand">'
        f'<span class="mj-mark">{svg}</span>'
        '<span class="mj-brand-text">'
        '<span class="mj-name">Mindful Journal</span>'
        '<span class="mj-tagline">local-first journaling</span>'
        "</span>"
        "</div>"
    )


def status_pill_html(available: bool, model_name: str = "", backend_label: str = "") -> str:
    if available:
        prefix = (backend_label or "local").lower()
        label = f"{esc(prefix)} · {esc(model_name)}" if model_name else f"{esc(prefix)} ready"
        return (
            f'<span class="mj-status mj-status-on">'
            f'<span class="mj-status-dot"></span>{label}</span>'
        )
    return (
        '<span class="mj-status mj-status-off">'
        '<span class="mj-status-dot"></span>offline · prompt-only</span>'
    )


def prompt_card_html(prompt: str, date_label: str) -> str:
    return (
        '<div class="mj-prompt-card">'
        f'<div class="mj-prompt-date">{esc(date_label)} · today\'s prompt</div>'
        f'<div class="mj-prompt-text">{esc(prompt)}</div>'
        "</div>"
    )


def offline_notice_html() -> str:
    return (
        '<div class="mj-notice">'
        '<div class="mj-eyebrow">Local AI unavailable</div>'
        "<p>You can still write and export this page. Start Ollama and pull "
        "<code>gemma4</code> or <code>qwen4</code>, or point "
        "<code>LLM_BACKEND=openai</code> at an OpenAI-compatible local server "
        "(LM Studio, llama.cpp server, vLLM, LocalAI), then refresh.</p>"
        "</div>"
    )


def crisis_html() -> str:
    return (
        '<div class="mj-crisis" role="alert">'
        "<div class=\"mj-crisis-title\">You don't have to carry this alone</div>"
        "<p>It sounds like things may feel really heavy right now. If you are thinking about "
        "harming yourself, please reach out to a person who can help, right now.</p>"
        "<ul>"
        "<li><strong>US &amp; Canada:</strong> call or text <strong>988</strong> "
        "(Suicide &amp; Crisis Lifeline)</li>"
        "<li><strong>UK &amp; Ireland:</strong> Samaritans, <strong>116 123</strong></li>"
        '<li><strong>Elsewhere:</strong> <a href="https://findahelpline.com" target="_blank" '
        'rel="noopener noreferrer">findahelpline.com</a></li>'
        "<li><strong>Immediate danger:</strong> call your local emergency number.</li>"
        "</ul>"
        "</div>"
    )


def _format_date(value) -> str:
    try:
        parsed = datetime.fromisoformat(str(value))
        return f"{parsed.strftime('%b')} {parsed.day}"
    except (TypeError, ValueError):
        return str(value or "")[:10]


def chip_html(text, extra_class: str = "") -> str:
    classes = "mj-chip" + (f" {extra_class}" if extra_class else "")
    return f'<span class="{classes}">{esc(text)}</span>'


def mood_badge_html(mood) -> str:
    if not mood:
        return ""
    return chip_html(f"arrived {mood}", "mj-mood-badge")


def framework_card_html(framework: dict) -> str:
    return (
        '<div class="mj-prompt-card mj-framework-card">'
        f'<div class="mj-prompt-date">{esc(framework.get("tagline"))}</div>'
        f'<div class="mj-prompt-text">{esc(framework.get("label"))}</div>'
        f'<p class="mj-framework-desc">{esc(framework.get("description"))}</p>'
        "</div>"
    )


def practice_prompt_html(practice: dict) -> str:
    date_label = _format_date(practice.get("created_at"))
    return (
        '<div class="mj-followup-card">'
        '<div class="mj-eyebrow">Last session</div>'
        f'<p class="mj-followup-text">{esc(practice.get("micro_practice"))}</p>'
        f'<div class="mj-followup-meta">{esc(date_label)} · how did it go?</div>'
        "</div>"
    )


def render_echoes_html(entries) -> str:
    if not entries:
        return ""
    items = []
    for item in entries:
        excerpt = (item.get("entry") or "").strip().replace("\n", " ")
        if len(excerpt) > 220:
            excerpt = excerpt[:220].rstrip() + "…"
        date_label = _format_date(item.get("created_at"))
        summary = item.get("summary")
        note = f'<div class="mj-echo-note">{esc(summary)}</div>' if summary else ""
        items.append(
            '<div class="mj-echo">'
            f'<div class="mj-echo-date">{esc(date_label)}</div>'
            f'<div class="mj-echo-excerpt">“{esc(excerpt)}”</div>'
            f"{note}"
            "</div>"
        )
    return (
        '<section class="mj-card mj-echoes">'
        '<div class="mj-eyebrow">Related entries</div>'
        '<p class="mj-echo-intro">Earlier entries close to today.</p>'
        + "".join(items)
        + "</section>"
    )


def render_mood_trend_html(rows) -> str:
    if not rows:
        return ""
    recent = rows[-14:]
    columns = []
    if len(recent) <= 8:
        day_labels = set(range(len(recent)))
    else:
        day_labels = {0, len(recent) // 2, len(recent) - 1}
    for index, row in enumerate(recent):
        try:
            valence = max(-2.0, min(2.0, float(row.get("valence", 0))))
        except (TypeError, ValueError):
            valence = 0.0
        bottom = 15 + (valence + 2) / 4 * 70
        tone = "is-high" if valence > 0.5 else "is-low" if valence < -0.5 else "is-mid"
        date_value = str(row.get("date", ""))
        day_label = date_value[8:10] if index in day_labels else ""
        title = f"{date_value}: {row.get('mood', '')}"
        columns.append(
            f'<div class="mj-mood-col" title="{esc(title)}">'
            '<div class="mj-mood-track">'
            f'<span class="mj-mood-dot {tone}" style="bottom: {bottom:.0f}%"></span>'
            "</div>"
            f'<span class="mj-mood-day">{esc(day_label)}</span>'
            "</div>"
        )
    latest = recent[-1].get("mood") or ""
    count = len(recent)
    return (
        '<section class="mj-card mj-mood-card">'
        '<div class="mj-eyebrow">Mood trend</div>'
        '<div class="mj-mood-head">'
        f'<span class="mj-mood-latest">{esc(latest)}</span>'
        f'<span class="mj-mood-sub">Last {count} check-in{"s" if count != 1 else ""}</span>'
        "</div>"
        '<div class="mj-mood-chart">' + "".join(columns) + "</div>"
        "</section>"
    )


def render_weekly_review_html(review: dict) -> str:
    if not isinstance(review, dict):
        return ""
    themes = review.get("themes") or []
    bright_spots = review.get("bright_spots") or []
    experiment = review.get("experiment") or review.get("gentle_challenge") or ""
    chips = "".join(f'<span class="mj-chip">{esc(theme)}</span>' for theme in themes)
    bright_items = "".join(f"<li>{esc(spot)}</li>" for spot in bright_spots)
    parts = ['<div class="mj-analysis">']
    parts.append(
        '<section class="mj-card mj-weekly">'
        '<div class="mj-eyebrow">This week</div>'
        f'<p class="mj-summary">{esc(review.get("observations"))}</p>'
        + (f'<div class="mj-chips">{chips}</div>' if chips else "")
        + (
            '<div class="mj-weekly-section">'
            '<div class="mj-subhead">What helped</div>'
            f'<ul class="mj-questions mj-bright">{bright_items}</ul>'
            "</div>"
            if bright_items
            else ""
        )
        + "</section>"
    )
    if experiment:
        parts.append(
            '<section class="mj-card mj-practice">'
            '<div class="mj-eyebrow">Next week</div>'
            f'<p class="mj-practice-text">{esc(experiment)}</p>'
            "</section>"
        )
    parts.append("</div>")
    return "".join(parts)


def empty_analysis_html(message: str) -> str:
    return (
        '<div class="mj-card mj-empty">'
        '<div class="mj-eyebrow">Note</div>'
        f"<p>{esc(message)}</p>"
        "</div>"
    )


def _intensity_dots(intensity) -> str:
    try:
        value = max(1, min(5, int(intensity)))
    except (TypeError, ValueError):
        value = 0
    dots = []
    for index in range(1, 6):
        css = "mj-dot is-on" if index <= value else "mj-dot"
        dots.append(f'<span class="{css}"></span>')
    return '<span class="mj-dots" aria-hidden="true">' + "".join(dots) + "</span>"


def _render_emotions(emotions) -> str:
    if not emotions:
        return ""
    items = []
    for emotion in emotions:
        items.append(
            '<div class="mj-emotion">'
            '<div class="mj-emotion-head">'
            f"<span>{esc(emotion.get('name'))}</span>"
            f"{_intensity_dots(emotion.get('intensity'))}"
            "</div>"
            f'<div class="mj-evidence">“{esc(emotion.get("evidence"))}”</div>'
            "</div>"
        )
    return '<div class="mj-emotions">' + "".join(items) + "</div>"


def _render_strengths(strengths) -> str:
    if not strengths:
        return ""
    items = []
    for strength in strengths:
        items.append(
            '<span class="mj-strength-item">'
            f'<strong>{esc(strength.get("name"))}</strong>'
            f'<span class="mj-strength-evidence">{esc(strength.get("evidence"))}</span>'
            "</span>"
        )
    return (
        '<div class="mj-strengths">'
        '<div class="mj-subhead">Strengths</div>'
        '<div class="mj-strength-list">' + "".join(items) + "</div>"
        "</div>"
    )


def _render_patterns(patterns) -> str:
    if not patterns:
        return ""
    items = []
    for pattern in patterns:
        note = pattern.get("note") or pattern.get("gentle_note") or ""
        items.append(
            '<div class="mj-item">'
            f'<div class="mj-item-title">{esc(pattern.get("name"))}</div>'
            f'<blockquote class="mj-quote">“{esc(pattern.get("evidence"))}”</blockquote>'
            f'<p class="mj-note">{esc(note)}</p>'
            "</div>"
        )
    return "".join(items)


def _render_reframes(reframes) -> str:
    if not reframes:
        return ""
    items = []
    for reframe in reframes:
        items.append(
            '<div class="mj-reframe">'
            f'<div class="mj-thought">“{esc(reframe.get("thought"))}”</div>'
            '<div class="mj-arrow" aria-hidden="true">↓</div>'
            f'<div class="mj-alt">{esc(reframe.get("alternative"))}</div>'
            "</div>"
        )
    return "".join(items)


def _render_questions(questions) -> str:
    if not questions:
        return ""
    items = "".join(f"<li>{esc(question)}</li>" for question in questions)
    return f'<ol class="mj-questions">{items}</ol>'


def _render_practice(practice) -> str:
    if not practice:
        return ""
    return (
        '<section class="mj-card mj-practice">'
        '<div class="mj-eyebrow">Practice</div>'
        f'<p class="mj-practice-text">{esc(practice)}</p>'
        "</section>"
    )


def render_summary_html(result: dict) -> str:
    """Render the summary, emotions, and strengths card for an analysis dict."""
    if not isinstance(result, dict):
        return ""
    summary = result.get("summary")
    emotions_html = _render_emotions(result.get("emotions"))
    strengths_html = _render_strengths(result.get("strengths"))
    if not (summary or emotions_html or strengths_html):
        return ""
    return (
        '<section class="mj-card mj-summary-card">'
        '<div class="mj-eyebrow">Summary</div>'
        + (f'<p class="mj-summary">{esc(summary)}</p>' if summary else "")
        + emotions_html
        + strengths_html
        + "</section>"
    )


def render_narrative_html(result: dict) -> str:
    """Render the first-person narrative rewrite of the entry."""
    if not isinstance(result, dict):
        return ""
    narrative = result.get("narrative")
    if not narrative:
        return ""
    return (
        '<section class="mj-card mj-narrative">'
        '<div class="mj-eyebrow">In your words</div>'
        f'<p class="mj-narrative-text">{esc(narrative)}</p>'
        "</section>"
    )


def _render_development(development) -> str:
    if not isinstance(development, dict):
        return ""
    rows = []
    labels = {
        "subject": "Inside of",
        "object": "Stepping back from",
        "growing_edge": "Growing edge",
    }
    for key, label in labels.items():
        value = str(development.get(key) or "").strip()
        if value:
            rows.append(
                '<div class="mj-dev-row">'
                f'<div class="mj-dev-label">{esc(label)}</div>'
                f'<p class="mj-dev-text">{esc(value)}</p>'
                "</div>"
            )
    question = str(development.get("question") or "").strip()
    if question:
        rows.append(
            '<div class="mj-dev-row">'
            '<div class="mj-dev-label">Question</div>'
            f'<p class="mj-dev-question">{esc(question)}</p>'
            "</div>"
        )
    return "".join(rows)


def render_development_html(result: dict) -> str:
    """Render the constructive-developmental lens as a card."""
    if not isinstance(result, dict):
        return ""
    inner = _render_development(result.get("development"))
    if not inner:
        return ""
    return (
        '<section class="mj-card mj-development">'
        '<div class="mj-eyebrow">Wider view</div>'
        f"{inner}</section>"
    )


def render_practice_html(result: dict) -> str:
    if not isinstance(result, dict):
        return ""
    return _render_practice(result.get("micro_practice"))


def analysis_tab_sections(result: dict):
    """Return (label, inner_html) pairs for the non-empty detail sections."""
    if not isinstance(result, dict):
        return []
    sections = []
    patterns = _render_patterns(result.get("patterns"))
    if patterns:
        sections.append(("Patterns", patterns))
    reframes = _render_reframes(result.get("reframes"))
    if reframes:
        sections.append(("Reframes", reframes))
    questions = _render_questions(result.get("questions"))
    if questions:
        sections.append(("Questions", questions))
    development = _render_development(result.get("development"))
    if development:
        sections.append(("Wider view", development))
    return sections


def render_detail_section_html(result: dict, name: str) -> str:
    """Render one detail section (patterns, reframes, questions, wider view)."""
    if not isinstance(result, dict):
        return ""
    renderers = {
        "patterns": ("Patterns", _render_patterns(result.get("patterns"))),
        "reframes": ("Reframes", _render_reframes(result.get("reframes"))),
        "questions": ("Questions", _render_questions(result.get("questions"))),
        "wider view": ("Wider view", _render_development(result.get("development"))),
        "development": ("Wider view", _render_development(result.get("development"))),
    }
    label, inner = renderers.get(name, ("", ""))
    if not inner:
        return ""
    return (
        f'<section class="mj-card mj-detail" data-section="{esc(name)}">'
        f'<div class="mj-eyebrow">{esc(label)}</div>'
        f"{inner}</section>"
    )


def render_analysis_html(result: dict) -> str:
    """Render a structured analysis dict as escaped HTML cards."""
    if not isinstance(result, dict):
        return empty_analysis_html("No structured reflection is available yet.")

    parts = ['<div class="mj-analysis">']
    parts.append(render_summary_html(result))
    parts.append(render_narrative_html(result))
    parts.append(render_practice_html(result))
    for name in ("patterns", "reframes", "questions", "wider view"):
        parts.append(render_detail_section_html(result, name))
    parts.append("</div>")
    return "".join(part for part in parts if part)
