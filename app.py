import json
import os
import random
from datetime import date, datetime

import streamlit as st

from frameworks import (
    FRAMEWORK_LABELS,
    FRAMEWORKS,
    compose_entry,
    field_widget_key,
    framework_key_from_prompt,
    framework_prompt_text,
    get_framework,
    has_required_fields,
)
from llm_analyzer import (
    DEFAULT_LENGTH,
    DEFAULT_TONE,
    LENGTH_STYLES,
    RESPONSE_STYLES,
    TONE_STYLES,
    LLMAnalyzer,
    analysis_to_markdown,
    entry_record_to_markdown,
    normalize_length,
    normalize_tone,
)
from memory import MOOD_LABELS, MemoryStore
from prompts import JOURNALING_PROMPTS
from safety import detect_crisis_language
from ui import (
    analysis_tab_sections,
    chip_html,
    crisis_html,
    empty_analysis_html,
    esc,
    framework_card_html,
    get_css,
    mood_badge_html,
    offline_notice_html,
    practice_prompt_html,
    prompt_card_html,
    render_detail_section_html,
    render_echoes_html,
    render_mood_trend_html,
    render_narrative_html,
    render_practice_html,
    render_summary_html,
    render_weekly_review_html,
    status_pill_html,
    wordmark_html,
)

STYLE_LABELS = {
    "listen": "Listen",
    "reframe": "Reframe",
    "practical": "Next step",
    "questions": "Ask me questions",
    "dive": "Dive deeper",
}

TONE_LABELS = {
    "warm": "Warm",
    "direct": "Direct",
    "curious": "Curious",
    "practical": "Practical",
}

LENGTH_LABELS = {
    "brief": "Brief",
    "balanced": "Balanced",
    "detailed": "Detailed",
}

MAX_DIVE_QUESTIONS = 3

PRACTICE_BUTTONS = (
    ("It helped", "done"),
    ("Partly", "partial"),
    ("Not yet", "not_yet"),
    ("Skip", "skip"),
)

PRACTICE_FEEDBACK = {
    "done": "Good.",
    "partial": "Good. Partial counts.",
    "not_yet": "No problem. It stays open.",
    "skip": "Skipped.",
}

PRACTICE_STATUS_CONTEXT = {
    "done": "They said it helped.",
    "partial": "They said they did part of it.",
    "not_yet": "They said they have not tried it yet.",
    "skip": "They chose to skip it.",
}


def describe_model(model):
    lower = model.lower()
    if "gemma" in lower:
        return f"{model} (balanced, thoughtful)"
    if "qwen" in lower:
        return f"{model} (strong reasoning, multilingual)"
    if "llama" in lower:
        return f"{model} (Llama family)"
    if "mistral" in lower:
        return f"{model} (creative, detailed)"
    return model


st.set_page_config(
    page_title="Mindful Journal",
    page_icon=":material/edit_note:",
    layout="centered",
    initial_sidebar_state="collapsed",
)

if "llm_analyzer" not in st.session_state:
    try:
        st.session_state.llm_analyzer = LLMAnalyzer()
        st.session_state.llm_available = True
        st.session_state.llm_error = ""
    except Exception as e:
        st.session_state.llm_analyzer = None
        st.session_state.llm_available = False
        st.session_state.llm_error = str(e)

memory = MemoryStore()
initial_memory_enabled = (
    memory.exists() and memory.get_setting("memory_enabled") == "1"
) or os.getenv("JOURNAL_MEMORY") == "1"

_initial_analyzer = st.session_state.get("llm_analyzer")
initial_tone = normalize_tone(
    getattr(_initial_analyzer, "tone", None)
    or os.getenv("JOURNAL_TONE")
    or DEFAULT_TONE
)
initial_length = normalize_length(
    getattr(_initial_analyzer, "length", None)
    or os.getenv("JOURNAL_LENGTH")
    or DEFAULT_LENGTH
)

DEFAULTS = {
    "current_prompt": None,
    "journal_entry": "",
    "analysis_complete": False,
    "analysis_result": None,
    "analysis_error": "",
    "conversation_history": [],
    "crisis_triggered": False,
    "dusk_mode": False,
    "summary_content": "",
    "summary_filename": "",
    "follow_up_input": "",
    "memory_enabled": initial_memory_enabled,
    "memory_error": "",
    "entry_mood": None,
    "entry_framework": "free",
    "related_entries": [],
    "practice_feedback": "",
    "weekly_review": None,
    "weekly_error": "",
    "confirm_delete": False,
    "tone_preference": initial_tone,
    "length_preference": initial_length,
    "pre_dialogue_active": False,
    "pre_dialogue_entry": "",
    "pre_dialogue_pairs": [],
    "pre_dialogue_question": "",
    "pre_dialogue_synthesis": "",
    "pre_dialogue_synthesis_rev": 0,
    "pre_dialogue_error": "",
    "past_search": "",
    "editing_past_id": None,
    "confirm_delete_entry_id": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

if "used_prompts" not in st.session_state:
    st.session_state.used_prompts = set()

if st.session_state.pop("clear_follow_up", False):
    st.session_state["follow_up_input"] = ""


def daily_prompt():
    """Return the same prompt for everyone on a given day."""
    return JOURNALING_PROMPTS[date.today().toordinal() % len(JOURNALING_PROMPTS)]


def get_new_prompt(exclude=None):
    """Pick a prompt that has not been shown recently, optionally excluding one."""
    used = st.session_state.setdefault("used_prompts", set())
    remaining = [prompt for prompt in JOURNALING_PROMPTS if prompt not in used]
    if exclude:
        remaining = [prompt for prompt in remaining if prompt != exclude]
    if not remaining:
        used.clear()
        remaining = [prompt for prompt in JOURNALING_PROMPTS if prompt != exclude]
    if not remaining:
        remaining = list(JOURNALING_PROMPTS)
    choice = random.choice(remaining)
    used.add(choice)
    return choice


def clear_pre_dialogue():
    """Reset the optional pre-reflection dialogue state."""
    st.session_state.pre_dialogue_active = False
    st.session_state.pre_dialogue_entry = ""
    st.session_state.pre_dialogue_pairs = []
    st.session_state.pre_dialogue_question = ""
    st.session_state.pre_dialogue_synthesis = ""
    st.session_state.pre_dialogue_error = ""


def reset_session():
    """Reset the journaling session"""
    st.session_state.current_prompt = None
    st.session_state.journal_entry = ""
    st.session_state.analysis_complete = False
    st.session_state.analysis_result = None
    st.session_state.analysis_error = ""
    st.session_state.conversation_history = []
    st.session_state.crisis_triggered = False
    st.session_state.summary_content = ""
    st.session_state.summary_filename = ""
    st.session_state.entry_mood = None
    st.session_state.entry_framework = "free"
    st.session_state.related_entries = []
    st.session_state.practice_feedback = ""
    st.session_state.weekly_review = None
    st.session_state.weekly_error = ""
    st.session_state.pop("mood_checkin", None)
    clear_pre_dialogue()
    for framework_key, framework in FRAMEWORKS.items():
        for field in framework["fields"]:
            st.session_state.pop(
                field_widget_key(framework_key, field["key"]), None
            )


def load_past_entry(row):
    """Reopen a saved page from local memory in the reflection view."""
    entry = row.get("entry") or ""
    prompt = row.get("prompt") or ""
    analysis = None
    if row.get("analysis_json"):
        try:
            analysis = json.loads(row["analysis_json"])
        except (TypeError, ValueError):
            analysis = None

    st.session_state.current_prompt = prompt
    st.session_state.journal_entry = entry
    st.session_state.analysis_complete = True
    st.session_state.analysis_result = analysis
    st.session_state.analysis_error = ""
    st.session_state.entry_mood = row.get("mood")
    st.session_state.entry_framework = framework_key_from_prompt(prompt)
    st.session_state.related_entries = []
    st.session_state.practice_feedback = ""
    st.session_state.weekly_review = None
    st.session_state.weekly_error = ""
    st.session_state.crisis_triggered = row.get("risk_level") == "high"
    history = [{"type": "user_entry", "content": entry}]
    if analysis:
        history.append({"type": "analysis", "content": analysis_to_markdown(analysis)})
    st.session_state.conversation_history = history
    st.session_state.editing_past_id = None
    st.session_state.confirm_delete_entry_id = None
    clear_pre_dialogue()


def create_filename():
    """Create a filename for the export"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"mindful_journal_{timestamp}.txt"


def _conversation_text():
    lines = []
    for message in st.session_state.conversation_history:
        if message.get("type") == "user_question":
            lines.append("You:")
            lines.append(message["content"])
            lines.append("")
        elif message.get("type") == "ai_response":
            lines.append("Companion:")
            lines.append(message["content"])
            lines.append("")
    return "\n".join(lines).strip()


def generate_export_content(include_summary=False):
    """Generate content for export"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "Mindful Journal Session",
        f"Date: {timestamp}",
        "=" * 50,
        "",
        "Journaling Prompt:",
        st.session_state.current_prompt or "",
        "",
    ]
    entry_framework = st.session_state.get("entry_framework", "free")
    if entry_framework != "free":
        lines.extend(
            [
                f"Format: {FRAMEWORK_LABELS.get(entry_framework, entry_framework)}",
                "",
            ]
        )
    if st.session_state.entry_mood:
        lines.extend([f"Mood check-in: {st.session_state.entry_mood}", ""])
    lines.extend(
        [
            "Your Reflection:",
            st.session_state.journal_entry or "",
            "",
        ]
    )

    if st.session_state.analysis_result:
        lines.append("Reflection:")
        lines.append("-" * 30)
        lines.append(analysis_to_markdown(st.session_state.analysis_result))
        lines.append("")
    else:
        fallback = next(
            (
                message["content"]
                for message in st.session_state.conversation_history
                if message.get("type") == "analysis"
            ),
            "",
        )
        if fallback:
            lines.append("Reflection Notes:")
            lines.append(fallback)
            lines.append("")

    conversation = _conversation_text()
    if conversation:
        lines.append("Conversation:")
        lines.append("-" * 30)
        lines.append(conversation)
        lines.append("")

    content = "\n".join(lines)

    if (
        include_summary
        and st.session_state.llm_available
        and st.session_state.llm_analyzer is not None
    ):
        try:
            reflection = (
                analysis_to_markdown(st.session_state.analysis_result)
                if st.session_state.analysis_result
                else ""
            )
            summary_prompt = f"""Please provide a concise summary of this journaling session focusing on:
1. Key emotions and themes
2. Main insights or reframes
3. Any small practice or next step
4. Questions worth revisiting

Prompt: {st.session_state.current_prompt}
Entry: {st.session_state.journal_entry}
Reflection:
{reflection}
Conversation:
{conversation}
"""
            summary_response = st.session_state.llm_analyzer.continue_conversation(
                [{"type": "user_entry", "content": summary_prompt}],
                "Please provide the summary as requested.",
            )
            content += (
                "\n" + "=" * 50 + "\nSESSION SUMMARY\n" + "=" * 50 + "\n\n"
                + summary_response + "\n"
            )
        except Exception:
            content += "\n(Summary generation failed - exported full session instead)\n"

    return content


def collect_past_context(entry, analyzer):
    """Gather practice continuity + related entries before saving today's page."""
    if not st.session_state.memory_enabled:
        return None, [], None, None

    parts = []
    latest_practice = memory.get_latest_practice()
    if latest_practice:
        date_label = (latest_practice.get("created_at") or "")[:10]
        status = latest_practice.get("practice_status")
        status_text = PRACTICE_STATUS_CONTEXT.get(
            status, "They have not answered how it went yet."
        )
        parts.append(
            f'On {date_label}, the user chose this small practice: '
            f'"{latest_practice.get("micro_practice")}". {status_text}'
        )

    embedding = None
    embedding_model = None
    related = []
    if analyzer is not None:
        embedding = analyzer.embed_text(entry)
        embedding_model = analyzer.embedding_model_name()
        if embedding:
            related = memory.find_similar(embedding, k=2, embedding_model=embedding_model)
            if related:
                lines = ["Possibly related past entries (for continuity only):"]
                for item in related:
                    excerpt = (item.get("entry") or "").strip().replace("\n", " ")
                    if len(excerpt) > 280:
                        excerpt = excerpt[:280].rstrip() + "…"
                    date_label = (item.get("created_at") or "")[:10]
                    lines.append(f'- {date_label}: "{excerpt}"')
                parts.append("\n".join(lines))

    return "\n\n".join(parts) or None, related, embedding, embedding_model


def run_reflection(entry_text, framework_key):
    """Analyze an entry, save it when memory is on, and switch to the reflection view."""
    entry = (entry_text or "").strip()
    if not entry:
        return
    framework = get_framework(framework_key)
    selected_mood = st.session_state.get("mood_checkin")
    st.session_state.journal_entry = entry
    st.session_state.entry_mood = selected_mood
    st.session_state.entry_framework = framework_key
    st.session_state.analysis_result = None
    st.session_state.analysis_error = ""
    st.session_state.summary_content = ""
    st.session_state.summary_filename = ""
    st.session_state.practice_feedback = ""
    st.session_state.weekly_review = None
    st.session_state.weekly_error = ""
    st.session_state.conversation_history = [
        {"type": "user_entry", "content": entry}
    ]
    if detect_crisis_language(entry):
        st.session_state.crisis_triggered = True

    analyzer = st.session_state.llm_analyzer
    past_context, related, embedding, embedding_model = collect_past_context(
        entry, analyzer
    )
    if selected_mood:
        mood_context = f"The user checked in feeling {selected_mood} before writing."
        past_context = (
            f"{past_context}\n\n{mood_context}" if past_context else mood_context
        )
    if framework_key != "free":
        framework_context = (
            f"The user is using a guided reflection format: {framework['label']}."
        )
        past_context = (
            f"{past_context}\n\n{framework_context}"
            if past_context
            else framework_context
        )
    st.session_state.related_entries = related

    result = None
    if st.session_state.llm_available and analyzer is not None:
        thinking = st.empty()
        thinking.markdown(
            '<div class="mj-thinking"><span class="mj-breath"></span>'
            "Analyzing your entry…</div>",
            unsafe_allow_html=True,
        )
        try:
            result = analyzer.analyze_entry(entry, past_context=past_context)
            st.session_state.analysis_result = result.model_dump()
            st.session_state.conversation_history.append(
                {"type": "analysis", "content": analysis_to_markdown(result)}
            )
            if result.risk_level == "high":
                st.session_state.crisis_triggered = True
        except Exception as e:
            st.session_state.analysis_error = str(e)
            st.session_state.conversation_history.append(
                {
                    "type": "analysis",
                    "content": "Analysis unavailable. Your reflection is saved.",
                }
            )
        thinking.empty()
    else:
        st.session_state.conversation_history.append(
            {
                "type": "analysis",
                "content": (
                    "Your reflection has been saved. Connect local AI to get analysis "
                    "and reframing."
                ),
            }
        )

    if st.session_state.memory_enabled:
        prompt_for_memory = (
            st.session_state.current_prompt
            if framework_key == "free"
            else framework_prompt_text(framework_key)
        )
        try:
            memory.ensure_schema()
            memory.save_entry(
                entry=entry,
                prompt=prompt_for_memory,
                analysis=result,
                mood=selected_mood,
                embedding=embedding,
                embedding_model=embedding_model,
            )
            st.session_state.memory_error = ""
        except Exception as e:
            st.session_state.memory_error = str(e)

    clear_pre_dialogue()
    st.session_state.analysis_complete = True


st.markdown(f"<style>{get_css(st.session_state.dusk_mode)}</style>", unsafe_allow_html=True)

header_left, header_mid, header_right = st.columns(
    [5, 1.35, 1.25], vertical_alignment="center"
)

with header_left:
    analyzer = st.session_state.llm_analyzer
    model_name = analyzer.model_name if analyzer is not None else ""
    backend_label = getattr(analyzer, "backend_label", "Ollama") if analyzer else ""
    st.markdown(
        '<div class="mj-header-row">'
        f"{wordmark_html()}"
        f"{status_pill_html(st.session_state.llm_available, model_name, backend_label)}"
        "</div>",
        unsafe_allow_html=True,
    )

with header_mid:
    if st.button("New page", key="new_entry"):
        reset_session()
        st.rerun()

with header_right:
    with st.popover("Settings", use_container_width=False):
        st.markdown('<div class="mj-pop-title">Local AI</div>', unsafe_allow_html=True)
        if st.session_state.llm_available and st.session_state.llm_analyzer is not None:
            current_analyzer = st.session_state.llm_analyzer
            current_backend = getattr(current_analyzer, "backend_label", "Ollama")
            current_base_url = getattr(current_analyzer, "base_url", "")
            available_models = current_analyzer.get_available_models()
            if available_models:
                current_model = current_analyzer.model_name
                selected_model = st.selectbox(
                    "Choose AI model",
                    options=available_models,
                    format_func=describe_model,
                    index=(
                        available_models.index(current_model)
                        if current_model in available_models
                        else 0
                    ),
                    key="model_select",
                )
                st.caption(f"Currently using **{current_model}**")
                if current_base_url:
                    st.caption(f"{current_backend} at `{current_base_url}`")
                if selected_model != current_model and st.button(
                    "Switch model", key="switch_model"
                ):
                    try:
                        st.session_state.llm_analyzer = LLMAnalyzer(
                            selected_model,
                            tone=st.session_state.get("tone_preference"),
                            length=st.session_state.get("length_preference"),
                        )
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to switch model: {e}")
            else:
                st.caption(
                    "No models found at this local endpoint. Pull or load a model, then "
                    "refresh."
                )
            with st.expander("Model tips"):
                st.code(
                    "ollama list\nollama pull gemma4\n# or: ollama pull qwen4\n"
                    "# OpenAI-compatible: set LLM_BACKEND=openai and LLM_BASE_URL",
                    language="bash",
                )
        else:
            st.caption("No local model server is reachable, so prompt-only mode is active.")
            with st.expander("Connect a local model"):
                st.code(
                    "ollama pull gemma4\n# or: ollama pull qwen4\n"
                    "# LM Studio / llama.cpp / vLLM / LocalAI:\n"
                    "LLM_BACKEND=openai\nLLM_BASE_URL=http://localhost:1234/v1",
                    language="bash",
                )
                st.caption("Then refresh this page.")
            if st.session_state.get("llm_error"):
                st.caption(f"Details: {st.session_state.llm_error}")

        st.divider()
        st.markdown(
            '<div class="mj-pop-title">Companion voice</div>', unsafe_allow_html=True
        )
        st.selectbox(
            "Tone",
            options=list(TONE_STYLES.keys()),
            format_func=lambda key: TONE_LABELS.get(key, key),
            key="tone_preference",
        )
        st.selectbox(
            "Response length",
            options=list(LENGTH_STYLES.keys()),
            format_func=lambda key: LENGTH_LABELS.get(key, key),
            key="length_preference",
        )
        active_analyzer = st.session_state.get("llm_analyzer")
        if active_analyzer is not None and hasattr(active_analyzer, "set_preferences"):
            active_analyzer.set_preferences(
                st.session_state.get("tone_preference"),
                st.session_state.get("length_preference"),
            )
        st.caption("Applies to reflections, weekly reviews, and follow-ups.")

        st.divider()
        st.markdown(
            '<div class="mj-pop-title">Journal memory</div>', unsafe_allow_html=True
        )
        memory_on = st.toggle("Remember entries on this device", key="memory_enabled")
        if memory_on:
            memory.ensure_schema()
            memory.set_setting("memory_enabled", "1")
            stats = memory.get_stats()
            if stats["count"]:
                page_label = "page" if stats["count"] == 1 else "pages"
                st.caption(
                    f"{stats['count']} {page_label} saved locally in "
                    f"`{memory.db_path.name}`."
                )
            else:
                st.caption(
                    "Nothing saved yet. Pages, moods, and follow-ups stay in a "
                    "local SQLite file."
                )
            if st.button(
                "Generate weekly reflection",
                key="weekly_review_btn",
                disabled=not (
                    st.session_state.llm_available
                    and st.session_state.llm_analyzer is not None
                ),
            ):
                recent = memory.get_recent_entries_for_review(days=7)
                if not recent:
                    st.session_state.weekly_error = (
                        "No entries in the last 7 days yet. Write a page first."
                    )
                    st.session_state.weekly_review = None
                else:
                    try:
                        with st.spinner("Building your weekly review…"):
                            review = st.session_state.llm_analyzer.generate_weekly_review(
                                recent
                            )
                        st.session_state.weekly_review = review.model_dump()
                        st.session_state.weekly_error = ""
                    except Exception as e:
                        st.session_state.weekly_error = str(e)
                        st.session_state.weekly_review = None
            if st.session_state.weekly_review:
                st.caption("Your weekly reflection is ready below.")
            elif st.session_state.weekly_error:
                st.caption(st.session_state.weekly_error)

            if stats["count"]:
                with st.expander("Past pages"):
                    search_query = st.text_input(
                        "Search saved pages",
                        key="past_search",
                        placeholder="Word or mood…",
                    )
                    recent_pages = memory.search_entries(search_query, limit=10)
                    if search_query.strip():
                        match_label = "match" if len(recent_pages) == 1 else "matches"
                        st.caption(f"{len(recent_pages)} {match_label}.")
                    if not recent_pages:
                        st.caption("No saved pages match that search.")
                    for past in recent_pages:
                        past_id = past["id"]
                        date_label = (past.get("created_at") or "")[:10]
                        excerpt = (past.get("entry") or "").strip().replace("\n", " ")
                        if len(excerpt) > 90:
                            excerpt = excerpt[:90].rstrip() + "…"
                        meta = date_label
                        if past.get("mood"):
                            meta = f"{meta} · {past['mood']}"
                        st.caption(f"{meta} — {excerpt}")
                        open_col, export_col, edit_col, delete_col = st.columns(4)
                        with open_col:
                            if st.button("Open", key=f"open_past_{past_id}"):
                                load_past_entry(past)
                                st.rerun()
                        with export_col:
                            st.download_button(
                                "Export",
                                data=entry_record_to_markdown(past),
                                file_name=f"mindful_journal_{date_label or past_id}.md",
                                mime="text/markdown",
                                key=f"download_past_{past_id}",
                            )
                        with edit_col:
                            if st.button("Edit", key=f"edit_past_{past_id}"):
                                st.session_state.editing_past_id = past_id
                                st.session_state.confirm_delete_entry_id = None
                                st.session_state[f"edit_text_{past_id}"] = (
                                    past.get("entry") or ""
                                )
                                st.rerun()
                        with delete_col:
                            if st.button("Delete", key=f"delete_past_{past_id}"):
                                st.session_state.confirm_delete_entry_id = past_id
                                st.session_state.editing_past_id = None
                                st.rerun()

                        if st.session_state.editing_past_id == past_id:
                            edit_key = f"edit_text_{past_id}"
                            if edit_key not in st.session_state:
                                st.session_state[edit_key] = past.get("entry") or ""
                            st.text_area(
                                "Edit page",
                                key=edit_key,
                                height=140,
                                label_visibility="collapsed",
                            )
                            st.caption("Editing the entry text keeps the saved reflection.")
                            save_col, cancel_col = st.columns(2)
                            with save_col:
                                if st.button(
                                    "Save changes",
                                    key=f"save_past_{past_id}",
                                    type="primary",
                                    disabled=not st.session_state[edit_key].strip(),
                                ):
                                    memory.update_entry_text(
                                        past_id, st.session_state[edit_key]
                                    )
                                    st.session_state.editing_past_id = None
                                    st.rerun()
                            with cancel_col:
                                if st.button(
                                    "Cancel edit", key=f"cancel_past_{past_id}"
                                ):
                                    st.session_state.editing_past_id = None
                                    st.rerun()

                        if st.session_state.confirm_delete_entry_id == past_id:
                            st.warning("Delete this page? This cannot be undone.")
                            delete_cols = st.columns(2)
                            with delete_cols[0]:
                                if st.button(
                                    "Delete page",
                                    key=f"confirm_delete_page_{past_id}",
                                    type="primary",
                                ):
                                    memory.delete_entry(past_id)
                                    st.session_state.confirm_delete_entry_id = None
                                    if st.session_state.editing_past_id == past_id:
                                        st.session_state.editing_past_id = None
                                    st.rerun()
                            with delete_cols[1]:
                                if st.button(
                                    "Keep page", key=f"cancel_delete_page_{past_id}"
                                ):
                                    st.session_state.confirm_delete_entry_id = None
                                    st.rerun()
                        st.markdown("---")
                st.download_button(
                    "Download history (JSON)",
                    data=memory.export_json(),
                    file_name="mindful_journal_history.json",
                    mime="application/json",
                    key="download_history",
                )
                if not st.session_state.confirm_delete:
                    if st.button("Delete local history", key="delete_history"):
                        st.session_state.confirm_delete = True
                        st.rerun()
                else:
                    st.warning("Delete all saved pages? This cannot be undone.")
                    confirm_left, confirm_right = st.columns(2)
                    with confirm_left:
                        if st.button(
                            "Yes, delete", key="confirm_delete_yes", type="primary"
                        ):
                            memory.delete_all()
                            st.session_state.confirm_delete = False
                            st.session_state.editing_past_id = None
                            st.session_state.confirm_delete_entry_id = None
                            st.session_state.weekly_review = None
                            st.session_state.weekly_error = ""
                            st.session_state.related_entries = []
                            st.rerun()
                    with confirm_right:
                        if st.button("Cancel", key="cancel_delete"):
                            st.session_state.confirm_delete = False
                            st.rerun()
        else:
            if memory.exists():
                memory.set_setting("memory_enabled", "0")
            st.caption("Memory is off. Entries stay in this session only.")
        if st.session_state.get("memory_error"):
            st.caption(f"Memory note: {st.session_state.memory_error}")

        st.divider()
        st.toggle("Dusk mode", key="dusk_mode")
        st.caption("Everything stays on this device.")

if st.session_state.crisis_triggered:
    st.markdown(crisis_html(), unsafe_allow_html=True)

if not st.session_state.llm_available:
    st.markdown(offline_notice_html(), unsafe_allow_html=True)

if st.session_state.memory_enabled and st.session_state.weekly_review:
    st.markdown(
        '<div class="mj-section-title">This week</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        render_weekly_review_html(st.session_state.weekly_review),
        unsafe_allow_html=True,
    )
elif st.session_state.memory_enabled and st.session_state.weekly_error:
    st.markdown(
        f'<div class="mj-hint">{esc(st.session_state.weekly_error)}</div>',
        unsafe_allow_html=True,
    )

if not st.session_state.analysis_complete and st.session_state.memory_enabled:
    open_practice = memory.get_latest_open_practice()
    if open_practice:
        st.markdown(practice_prompt_html(open_practice), unsafe_allow_html=True)
        practice_cols = st.columns(len(PRACTICE_BUTTONS))
        for column, (label, status) in zip(
            practice_cols, PRACTICE_BUTTONS, strict=True
        ):
            with column:
                if st.button(label, key=f"practice_{open_practice['id']}_{status}"):
                    memory.set_practice_status(open_practice["id"], status)
                    st.session_state.practice_feedback = PRACTICE_FEEDBACK[status]
                    st.rerun()
    if st.session_state.practice_feedback:
        st.markdown(
            f'<div class="mj-hint">{esc(st.session_state.practice_feedback)}</div>',
            unsafe_allow_html=True,
        )

framework_key = st.session_state.get("framework", "free")
framework = get_framework(framework_key)
if not st.session_state.analysis_complete:
    st.markdown('<div class="mj-eyebrow">Format</div>', unsafe_allow_html=True)
    st.radio(
        "Format",
        options=list(FRAMEWORKS.keys()),
        format_func=lambda key: FRAMEWORK_LABELS.get(key, key),
        horizontal=True,
        label_visibility="collapsed",
        key="framework",
    )
    framework_key = st.session_state.get("framework", "free")
    framework = get_framework(framework_key)

if not st.session_state.analysis_complete:
    if framework_key == "free":
        if st.session_state.current_prompt is None:
            prompt = daily_prompt()
            st.session_state.current_prompt = prompt
            st.session_state.used_prompts.add(prompt)
        now = datetime.now()
        date_label = f"{now.strftime('%A, %B')} {now.day}"
        st.markdown(
            prompt_card_html(st.session_state.current_prompt, date_label),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(framework_card_html(framework), unsafe_allow_html=True)

if not st.session_state.analysis_complete:
    if framework_key == "free" and st.button("New prompt", key="new_prompt"):
        previous = st.session_state.current_prompt
        reset_session()
        st.session_state.current_prompt = get_new_prompt(exclude=previous)
        st.rerun()

    st.markdown('<div class="mj-eyebrow">Mood</div>', unsafe_allow_html=True)
    st.radio(
        "Mood",
        options=MOOD_LABELS,
        index=None,
        horizontal=True,
        key="mood_checkin",
        label_visibility="collapsed",
    )

    if framework_key == "free":
        journal_text = st.text_area(
            "Your reflection",
            value=st.session_state.journal_entry,
            height=280,
            placeholder="What's on your mind?",
        )
        entry_text = journal_text.strip()
        can_submit = len(entry_text) >= 10
        hint_text = "A few sentences is enough."
    else:
        values = {}
        with st.container(key="guided_fields"):
            for field in framework["fields"]:
                value = st.text_area(
                    field["label"],
                    key=field_widget_key(framework_key, field["key"]),
                    height=field.get("height", 96),
                    placeholder=field.get("placeholder", ""),
                )
                values[field["key"]] = value
        entry_text = compose_entry(framework_key, values)
        can_submit = has_required_fields(framework_key, values) and len(entry_text) >= 10
        hint_text = "Short answers are fine."

    if st.session_state.pre_dialogue_active:
        st.markdown(
            '<div class="mj-section-title">Dive deeper</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="mj-hint">One question at a time. Answers and the synthesized '
            "entry stay in this session.</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Your original entry"):
            st.markdown(
                f'<div class="mj-entry-text">{esc(st.session_state.pre_dialogue_entry)}</div>',
                unsafe_allow_html=True,
            )
        for pair in st.session_state.pre_dialogue_pairs:
            with st.chat_message("assistant"):
                st.markdown(pair["question"])
            with st.chat_message("user"):
                st.markdown(pair["answer"])

        if st.session_state.pre_dialogue_synthesis:
            st.markdown(
                '<div class="mj-eyebrow">Your synthesized entry</div>',
                unsafe_allow_html=True,
            )
            editor_key = (
                f"dive_synthesis_editor_{st.session_state.pre_dialogue_synthesis_rev}"
            )
            if editor_key not in st.session_state:
                st.session_state[editor_key] = st.session_state.pre_dialogue_synthesis
            st.text_area(
                "Synthesized entry",
                key=editor_key,
                height=220,
                label_visibility="collapsed",
            )
            editor_text = st.session_state.get(editor_key, "").strip()
            synth_col, regen_col, back_col = st.columns(
                [1.4, 1.4, 1.3], vertical_alignment="center"
            )
            with synth_col:
                reflect_synth = st.button(
                    "Reflect on this",
                    type="primary",
                    disabled=len(editor_text) < 10,
                    key="dive_reflect",
                )
            with regen_col:
                regen_clicked = st.button(
                    "Regenerate synthesis",
                    key="dive_regen",
                    disabled=not st.session_state.pre_dialogue_pairs,
                )
            with back_col:
                back_clicked = st.button("Back to writing", key="dive_back_synth")
            if st.session_state.pre_dialogue_error:
                st.error(st.session_state.pre_dialogue_error)
            if reflect_synth:
                run_reflection(editor_text, framework_key)
                st.rerun()
            if regen_clicked:
                try:
                    with st.spinner("Synthesizing your entry…"):
                        st.session_state.pre_dialogue_synthesis = (
                            st.session_state.llm_analyzer.synthesize_reflection(
                                st.session_state.pre_dialogue_entry,
                                st.session_state.pre_dialogue_pairs,
                            )
                        )
                        st.session_state.pre_dialogue_synthesis_rev += 1
                    st.session_state.pre_dialogue_error = ""
                except Exception as e:
                    st.session_state.pre_dialogue_error = str(e)
                st.rerun()
            if back_clicked:
                entry_back = st.session_state.pre_dialogue_entry
                clear_pre_dialogue()
                if framework_key == "free":
                    st.session_state.journal_entry = entry_back
                st.rerun()
        else:
            pending_question = st.session_state.pre_dialogue_question
            if (
                pending_question
                and len(st.session_state.pre_dialogue_pairs) < MAX_DIVE_QUESTIONS
            ):
                with st.chat_message("assistant"):
                    st.markdown(pending_question)
                answer_key = f"dive_answer_{len(st.session_state.pre_dialogue_pairs)}"
                answer = st.text_area(
                    "Your answer",
                    key=answer_key,
                    height=100,
                    placeholder="Say a little more...",
                )
                send_col, synth_col, back_col = st.columns(
                    [1.3, 1.5, 1.3], vertical_alignment="center"
                )
                with send_col:
                    send_next = st.button(
                        "Send answer",
                        type="primary",
                        disabled=len(answer.strip()) < 2,
                        key="dive_send",
                    )
                with synth_col:
                    synth_clicked = st.button(
                        "Synthesize my entry",
                        key="dive_synth",
                        disabled=not st.session_state.pre_dialogue_pairs,
                    )
                with back_col:
                    back_clicked = st.button("Back to writing", key="dive_back")
            else:
                send_next = False
                synth_clicked = st.button(
                    "Synthesize my entry",
                    type="primary",
                    key="dive_synth",
                    disabled=not st.session_state.pre_dialogue_pairs,
                )
                back_clicked = st.button("Back to writing", key="dive_back")
                if not st.session_state.pre_dialogue_pairs:
                    st.caption(
                        "No answered questions yet. Go back to writing to edit the entry."
                    )
            if st.session_state.pre_dialogue_error:
                st.error(st.session_state.pre_dialogue_error)
            if send_next:
                pairs = list(st.session_state.pre_dialogue_pairs) + [
                    {
                        "question": st.session_state.pre_dialogue_question,
                        "answer": answer.strip(),
                    }
                ]
                st.session_state.pre_dialogue_pairs = pairs
                st.session_state.pre_dialogue_error = ""
                if len(pairs) < MAX_DIVE_QUESTIONS:
                    try:
                        with st.spinner("Thinking of the next question…"):
                            st.session_state.pre_dialogue_question = (
                                st.session_state.llm_analyzer.dive_question(
                                    st.session_state.pre_dialogue_entry, pairs
                                )
                            )
                    except Exception as e:
                        st.session_state.pre_dialogue_error = str(e)
                        st.session_state.pre_dialogue_question = ""
                else:
                    st.session_state.pre_dialogue_question = ""
                st.rerun()
            if synth_clicked:
                try:
                    with st.spinner("Synthesizing your entry…"):
                        st.session_state.pre_dialogue_synthesis = (
                            st.session_state.llm_analyzer.synthesize_reflection(
                                st.session_state.pre_dialogue_entry,
                                st.session_state.pre_dialogue_pairs,
                            )
                        )
                        st.session_state.pre_dialogue_synthesis_rev += 1
                    st.session_state.pre_dialogue_error = ""
                except Exception as e:
                    st.session_state.pre_dialogue_error = str(e)
                st.rerun()
            if back_clicked:
                entry_back = st.session_state.pre_dialogue_entry
                clear_pre_dialogue()
                if framework_key == "free":
                    st.session_state.journal_entry = entry_back
                st.rerun()
    else:
        dive_available = (
            st.session_state.llm_available
            and st.session_state.llm_analyzer is not None
        )
        if dive_available:
            reflect_col, dive_col, hint_col = st.columns(
                [1.1, 1.3, 2.6], vertical_alignment="center"
            )
        else:
            reflect_col, hint_col = st.columns([1.2, 3], vertical_alignment="center")
            dive_col = None
        with reflect_col:
            submit_clicked = st.button(
                "Reflect",
                type="primary",
                disabled=not can_submit,
            )
        dive_clicked = False
        if dive_col is not None:
            with dive_col:
                dive_clicked = st.button(
                    "Dive deeper",
                    disabled=not can_submit,
                    key="start_dive",
                )
        with hint_col:
            st.markdown(
                f'<div class="mj-hint">{esc(hint_text)}</div>',
                unsafe_allow_html=True,
            )

        if submit_clicked and can_submit:
            run_reflection(entry_text, framework_key)
            st.rerun()
        if dive_clicked and can_submit:
            entry = entry_text.strip()
            st.session_state.journal_entry = entry
            st.session_state.pre_dialogue_active = True
            st.session_state.pre_dialogue_entry = entry
            st.session_state.pre_dialogue_pairs = []
            st.session_state.pre_dialogue_question = ""
            st.session_state.pre_dialogue_synthesis = ""
            st.session_state.pre_dialogue_error = ""
            try:
                with st.spinner("Thinking of a question…"):
                    st.session_state.pre_dialogue_question = (
                        st.session_state.llm_analyzer.dive_question(entry, [])
                    )
            except Exception as e:
                st.session_state.pre_dialogue_error = str(e)
            st.rerun()

    if not st.session_state.pre_dialogue_active and st.session_state.memory_enabled:
        trend = memory.get_mood_trend(days=21)
        if len(trend) >= 2:
            st.markdown(render_mood_trend_html(trend), unsafe_allow_html=True)
else:
    st.markdown('<div class="mj-eyebrow">Your entry</div>', unsafe_allow_html=True)
    badges = []
    entry_framework = st.session_state.get("entry_framework", "free")
    if entry_framework != "free":
        badges.append(
            chip_html(FRAMEWORK_LABELS.get(entry_framework, entry_framework))
        )
    if st.session_state.entry_mood:
        badges.append(mood_badge_html(st.session_state.entry_mood))
    if badges:
        st.markdown(
            f'<div class="mj-chips mj-entry-badges">{"".join(badges)}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div class="mj-entry-text">{esc(st.session_state.journal_entry)}</div>',
        unsafe_allow_html=True,
    )

if st.session_state.analysis_complete:
    if st.session_state.analysis_result:
        st.markdown(
            '<div class="mj-section-title">Reflection</div>',
            unsafe_allow_html=True,
        )
        result = st.session_state.analysis_result
        summary_html = render_summary_html(result)
        if summary_html:
            st.markdown(summary_html, unsafe_allow_html=True)
        narrative_html = render_narrative_html(result)
        if narrative_html:
            st.markdown(narrative_html, unsafe_allow_html=True)
        practice_html = render_practice_html(result)
        if practice_html:
            st.markdown(practice_html, unsafe_allow_html=True)
        sections = analysis_tab_sections(result)
        if len(sections) > 1:
            tabs = st.tabs([label for label, _ in sections])
            for tab, (_label, inner) in zip(tabs, sections, strict=True):
                with tab:
                    st.markdown(
                        f'<div class="mj-tab-body">{inner}</div>',
                        unsafe_allow_html=True,
                    )
        elif len(sections) == 1:
            st.markdown(
                render_detail_section_html(result, sections[0][0].lower()),
                unsafe_allow_html=True,
            )
    elif st.session_state.analysis_error:
        st.markdown(
            empty_analysis_html(
                "The local model could not finish a structured reflection, but your "
                "entry is saved. Try again or switch models in Settings."
            ),
            unsafe_allow_html=True,
        )
        with st.expander("What went wrong?"):
            st.code(st.session_state.analysis_error)
    else:
        st.markdown(
            empty_analysis_html(
                "Your reflection is saved. Connect a local model in Settings to get a "
                "reflection, reframes, and follow-up conversation."
            ),
            unsafe_allow_html=True,
        )

    if st.session_state.related_entries:
        st.markdown(
            render_echoes_html(st.session_state.related_entries),
            unsafe_allow_html=True,
        )

    messages = [
        message
        for message in st.session_state.conversation_history
        if message.get("type") in ("user_question", "ai_response")
    ]
    if messages:
        st.markdown(
            '<div class="mj-section-title">Conversation</div>',
            unsafe_allow_html=True,
        )
        for message in messages:
            role = "user" if message["type"] == "user_question" else "assistant"
            with st.chat_message(role):
                st.markdown(message["content"])

    if st.session_state.llm_available and st.session_state.llm_analyzer is not None:
        st.markdown(
            '<div class="mj-section-title">Follow-up</div>',
            unsafe_allow_html=True,
        )
        st.radio(
            "Response style",
            options=list(RESPONSE_STYLES.keys()),
            index=1,
            format_func=lambda key: STYLE_LABELS.get(key, key),
            horizontal=True,
            label_visibility="collapsed",
            key="response_style",
        )
        user_question = st.text_area(
            "Your question or additional thoughts",
            height=110,
            placeholder=(
                "Ask a question, share more, or say what you're still sitting with…"
            ),
            label_visibility="collapsed",
            key="follow_up_input",
        )
        send_col, hint_col = st.columns([1, 4], vertical_alignment="center")
        with send_col:
            send_clicked = st.button(
                "Send",
                type="primary",
                disabled=len(user_question.strip()) < 3,
            )
        with hint_col:
            st.markdown(
                '<div class="mj-hint">Follow-ups stay in this session only.</div>',
                unsafe_allow_html=True,
            )

        if send_clicked and len(user_question.strip()) >= 3:
            question = user_question.strip()
            if detect_crisis_language(question):
                st.session_state.crisis_triggered = True
                st.markdown(crisis_html(), unsafe_allow_html=True)
            analyzer = st.session_state.llm_analyzer
            history = list(st.session_state.conversation_history)
            with st.chat_message("user"):
                st.markdown(question)
            response_text = ""
            with st.chat_message("assistant"):
                try:
                    response_text = st.write_stream(
                        analyzer.stream_conversation(
                            history,
                            question,
                            st.session_state.get("response_style") or "reframe",
                        )
                    )
                except Exception as e:
                    st.error(f"Unable to continue conversation: {e}")
            if response_text:
                st.session_state.conversation_history.append(
                    {"type": "user_question", "content": question}
                )
                st.session_state.conversation_history.append(
                    {"type": "ai_response", "content": response_text}
                )
                st.session_state.clear_follow_up = True
                st.rerun()

    st.markdown(
        '<div class="mj-section-title">Export</div>', unsafe_allow_html=True
    )
    export_left, export_right = st.columns(2)
    with export_left:
        st.markdown(
            '<div class="mj-card-label">Full session</div>', unsafe_allow_html=True
        )
        st.download_button(
            "Download full session",
            data=generate_export_content(include_summary=False),
            file_name=create_filename(),
            mime="text/plain",
        )
    with export_right:
        st.markdown(
            '<div class="mj-card-label">Short summary</div>', unsafe_allow_html=True
        )
        if st.session_state.llm_available and st.session_state.llm_analyzer is not None:
            if st.button("Prepare summary", key="prepare_summary"):
                try:
                    st.session_state.summary_content = generate_export_content(
                        include_summary=True
                    )
                    st.session_state.summary_filename = create_filename().replace(
                        ".txt", "_summary.txt"
                    )
                except Exception as e:
                    st.error(f"Failed to generate summary: {e}")
            if st.session_state.summary_content:
                st.download_button(
                    "Download summary",
                    data=st.session_state.summary_content,
                    file_name=st.session_state.summary_filename,
                    mime="text/plain",
                    key="summary_download",
                )
        else:
            st.markdown(
                '<div class="mj-hint">Summary export needs a local model.</div>',
                unsafe_allow_html=True,
            )

st.markdown(
    '<div class="mj-footer">Local-only reflection · not a substitute for professional '
    "care · your words stay on this device</div>",
    unsafe_allow_html=True,
)
