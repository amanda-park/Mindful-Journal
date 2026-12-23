"""
LLM Analyzer for emotional content analysis and cognitive distortion identification
"""

import json
import os
import re
from typing import Literal

import ollama
from pydantic import BaseModel, Field

from local_llm import (
    BACKEND_LABELS,
    OpenAICompatibleClient,
    resolve_backend_name,
    resolve_base_url,
    resolve_embed_base_url,
    resolve_timeout,
)
from safety import detect_crisis_language

DEFAULT_MODEL = "gemma4"
FALLBACK_MODELS = ("gemma4", "qwen4", "gemma3", "qwen3", "llama3.2", "mistral")
EMBED_MODEL_PREFIXES = (
    "nomic-embed-text",
    "mxbai-embed-large",
    "embeddinggemma",
    "bge-m3",
    "snowflake-arctic-embed",
    "all-minilm",
)

TONE_STYLES = {
    "warm": (
        "Use a warm, encouraging voice. Name what is there with care before offering "
        "another angle."
    ),
    "direct": (
        "Be direct and plain-spoken. Say what you notice clearly and skip filler."
    ),
    "curious": (
        "Stay curious and question-led. Favor questions that help the writer think over "
        "quick conclusions."
    ),
    "practical": (
        "Keep the voice grounded and practical. Favor concrete observations and next steps."
    ),
}

LENGTH_STYLES = {
    "brief": (
        "Keep prose compact: summary in 1-2 sentences, narrative in 2-3 sentences, at most "
        "2 items per list, and conversation replies under about 80 words."
    ),
    "balanced": (
        "Keep prose balanced: summary in 2-4 sentences, narrative in 3-5 sentences, 2-4 "
        "items per list, and conversation replies under about 160 words."
    ),
    "detailed": (
        "Go deeper when useful: summary in 3-5 sentences, narrative in 5-7 sentences, up "
        "to the schema item limits, and conversation replies up to about 320 words."
    ),
}

DEFAULT_TONE = "warm"
DEFAULT_LENGTH = "balanced"


def normalize_tone(value):
    raw = (value or "").strip().lower()
    return raw if raw in TONE_STYLES else DEFAULT_TONE


def normalize_length(value):
    raw = (value or "").strip().lower()
    return raw if raw in LENGTH_STYLES else DEFAULT_LENGTH


def preference_instruction(tone=None, length=None):
    tone_key = normalize_tone(tone or os.getenv("JOURNAL_TONE") or DEFAULT_TONE)
    length_key = normalize_length(
        length or os.getenv("JOURNAL_LENGTH") or DEFAULT_LENGTH
    )
    return (
        f"Voice preference: {TONE_STYLES[tone_key]} "
        f"Length preference: {LENGTH_STYLES[length_key]}"
    )


RESPONSE_STYLES = {
    "listen": (
        "Respond as a warm, attentive listener. Reflect back what you heard, validate the "
        "feeling, and do not rush into advice or reframing unless the user explicitly asks."
    ),
    "reframe": (
        "Offer a balanced reframe when it is useful. Stay warm and direct, reference the "
        "user's own words, and avoid sounding clinical or preachy."
    ),
    "practical": (
        "Offer one or two concrete, realistic next steps the user could try. Keep the tone "
        "warm and collaborative, and do not overwhelm them with a long list."
    ),
    "questions": (
        "Respond mostly with two or three thoughtful, open-ended questions that help the user "
        "explore their own experience. Keep any commentary brief and validating."
    ),
    "dive": (
        "Act as a Socratic and motivational-interviewing companion. Ask one focused question "
        "at a time that helps the user see the situation from another angle, notice an "
        "assumption they are making, or connect the moment to what matters to them. Keep "
        "reflection brief and do not stack multiple questions."
    ),
}


class Emotion(BaseModel):
    name: str = Field(description="A single emotion word or short phrase, e.g. 'anxious'.")
    intensity: int = Field(
        ge=1, le=5, description="How strongly this emotion shows up, from 1 to 5."
    )
    evidence: str = Field(description="A short quote or close paraphrase from the entry.")


class Pattern(BaseModel):
    name: str = Field(
        description="Plain-language name of a thinking pattern, e.g. 'Catastrophizing'."
    )
    evidence: str = Field(description="A short quote from the entry where this pattern appears.")
    note: str = Field(
        description="A plain, non-judgmental observation or reframe about this pattern."
    )


class Strength(BaseModel):
    name: str = Field(description="A strength, value, or resource visible in the entry.")
    evidence: str = Field(description="A short quote or close paraphrase that shows this.")


class Reframe(BaseModel):
    thought: str = Field(description="An unhelpful thought or assumption from the entry.")
    alternative: str = Field(
        description="A balanced, believable alternative perspective the user could consider."
    )


class DevelopmentalLens(BaseModel):
    subject: str = Field(
        default="",
        description=(
            "What the writer may be inside of or caught in (subject to) in this entry, "
            "described in plain language without assigning a stage."
        ),
    )
    object: str = Field(
        default="",
        description="What the writer can already step back from and look at more clearly.",
    )
    growing_edge: str = Field(
        default="",
        description=(
            "One small stretch that widens perspective from where the writer already is, "
            "without pushing or overreaching."
        ),
    )
    question: str = Field(
        default="",
        description="One question that invites a wider, more self-authored perspective.",
    )


class WeeklyReview(BaseModel):
    themes: list[str] = Field(
        default_factory=list, description="Two to four recurring themes from the week."
    )
    observations: str = Field(
        description="Two to four warm, grounded sentences noticing patterns without judgment."
    )
    bright_spots: list[str] = Field(
        default_factory=list,
        description="Up to three moments, strengths, or practices that seemed to help.",
    )
    experiment: str = Field(
        description="One optional question or small experiment for the coming week."
    )


class AnalysisResult(BaseModel):
    summary: str = Field(description="Two to four grounded sentences about the entry.")
    narrative: str = Field(
        default="",
        description=(
            "A short first-person journal entry retelling the reflection in the writer's "
            "own voice. Keep their wording and add no facts that are not in the entry."
        ),
    )
    emotions: list[Emotion] = Field(
        default_factory=list, description="Up to five emotions present in the entry."
    )
    patterns: list[Pattern] = Field(
        default_factory=list, description="Up to four thinking patterns worth noticing."
    )
    strengths: list[Strength] = Field(
        default_factory=list, description="Up to three strengths or resources already showing up."
    )
    reframes: list[Reframe] = Field(
        default_factory=list, description="Up to three balanced reframing suggestions."
    )
    questions: list[str] = Field(
        default_factory=list, description="Up to four open-ended questions for reflection."
    )
    micro_practice: str = Field(
        description="One small, concrete, optional practice for the next day or two."
    )
    development: DevelopmentalLens = Field(
        default_factory=DevelopmentalLens,
        description=(
            "A constructive-developmental (Kegan-style subject-object) lens on the entry. "
            "Never assign a stage, level, or type."
        ),
    )
    risk_level: Literal["none", "low", "high"] = Field(
        description=(
            "Use 'high' only for explicit suicidal or self-harm content, 'low' for less direct "
            "hopelessness, and 'none' otherwise."
        )
    )
    risk_notes: str = Field(
        default="", description="Brief, neutral note when risk_level is low or high; else empty."
    )


def _model_names_from_response(response):
    """Extract model names from dict- or object-style Ollama list responses."""
    if isinstance(response, dict):
        models = response.get("models", [])
    else:
        models = getattr(response, "models", [])

    names = []
    for model in models:
        if isinstance(model, dict):
            name = model.get("model") or model.get("name")
        else:
            name = getattr(model, "model", None) or getattr(model, "name", None)
        if name:
            names.append(name)
    return names


def _response_content(response):
    """Read message content from a dict or typed Ollama response."""
    if isinstance(response, dict):
        message = response.get("message", {})
        return message.get("content", "") if isinstance(message, dict) else message.content
    message = getattr(response, "message", None)
    if message is None:
        return ""
    if isinstance(message, dict):
        return message.get("content", "")
    return getattr(message, "content", "") or ""


def _analysis_dict(analysis):
    if isinstance(analysis, AnalysisResult):
        return analysis.model_dump()
    if isinstance(analysis, dict):
        return analysis
    raise TypeError("analysis must be an AnalysisResult or dict")


def analysis_to_markdown(analysis) -> str:
    """Format a structured analysis as readable markdown for exports and chat context."""
    data = _analysis_dict(analysis)
    lines = []

    if data.get("summary"):
        lines.append("### Summary")
        lines.append(data["summary"])

    if data.get("narrative"):
        lines.append("\n### Narrative")
        lines.append(data["narrative"])

    emotions = data.get("emotions") or []
    if emotions:
        lines.append("\n### Emotions")
        for emotion in emotions:
            lines.append(
                f"- **{emotion.get('name', '')}** ({emotion.get('intensity', '?')}/5) — "
                f"\"{emotion.get('evidence', '')}\""
            )

    patterns = data.get("patterns") or []
    if patterns:
        lines.append("\n### Patterns")
        for pattern in patterns:
            lines.append(
                f"- **{pattern.get('name', '')}**: \"{pattern.get('evidence', '')}\" "
                f"{pattern.get('note', '')}"
            )

    strengths = data.get("strengths") or []
    if strengths:
        lines.append("\n### Strengths")
        for strength in strengths:
            lines.append(
                f"- **{strength.get('name', '')}**: \"{strength.get('evidence', '')}\""
            )

    reframes = data.get("reframes") or []
    if reframes:
        lines.append("\n### Reframes")
        for reframe in reframes:
            lines.append(
                f"- \"{reframe.get('thought', '')}\" -> {reframe.get('alternative', '')}"
            )

    questions = data.get("questions") or []
    if questions:
        lines.append("\n### Questions")
        for index, question in enumerate(questions, start=1):
            lines.append(f"{index}. {question}")

    if data.get("micro_practice"):
        lines.append("\n### Practice")
        lines.append(data["micro_practice"])

    development = data.get("development") or {}
    if isinstance(development, dict) and any(
        str(development.get(key) or "").strip()
        for key in ("subject", "object", "growing_edge", "question")
    ):
        lines.append("\n### Wider view")
        if development.get("subject"):
            lines.append(f"- **Inside of:** {development['subject']}")
        if development.get("object"):
            lines.append(f"- **Stepping back from:** {development['object']}")
        if development.get("growing_edge"):
            lines.append(f"- **Growing edge:** {development['growing_edge']}")
        if development.get("question"):
            lines.append(f"- **Question:** {development['question']}")

    if data.get("risk_level") == "high" and data.get("risk_notes"):
        lines.append("\n### Safety note")
        lines.append(data["risk_notes"])

    return "\n".join(lines).strip()


def entry_record_to_markdown(record) -> str:
    """Format a saved memory row as a portable markdown page."""
    record = record or {}
    lines = ["# Mindful Journal", ""]
    created_at = record.get("created_at") or ""
    if created_at:
        lines.append(f"**Date:** {created_at}")
    if record.get("mood"):
        lines.append(f"**Mood:** {record['mood']}")
    if record.get("prompt"):
        lines.append(f"**Prompt:** {record['prompt']}")
    lines.extend(["", "## Entry", "", record.get("entry") or "", ""])

    analysis = None
    raw_analysis = record.get("analysis_json")
    if isinstance(raw_analysis, dict):
        analysis = raw_analysis
    elif isinstance(raw_analysis, str) and raw_analysis.strip():
        try:
            analysis = json.loads(raw_analysis)
        except json.JSONDecodeError:
            analysis = None

    if analysis:
        lines.extend(["## Reflection", "", analysis_to_markdown(analysis), ""])
    elif record.get("summary"):
        lines.extend(["## Reflection", "", record["summary"], ""])
    elif record.get("micro_practice"):
        lines.extend(["## Practice", "", record["micro_practice"], ""])

    if record.get("practice_status"):
        lines.extend([f"**Practice follow-up:** {record['practice_status']}", ""])
    return "\n".join(lines).strip() + "\n"


def _strip_plain_text(content):
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(
            r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", text, flags=re.DOTALL
        ).strip()
    return text


def _embedding_input(model, text):
    """Apply task prefixes required by models trained with them."""
    name = (model or "").strip().lower().split(":", 1)[0]
    if name.startswith(("embeddinggemma-2", "embeddinggemma2")):
        return f"task: sentence similarity | query: {text}"
    return text


class LLMAnalyzer:
    def __init__(self, model_name=None, backend=None, base_url=None, tone=None, length=None):
        """Initialize the analyzer against Ollama or an OpenAI-compatible local server."""
        self.backend = resolve_backend_name(backend)
        self.backend_label = BACKEND_LABELS.get(self.backend, self.backend)
        self.base_url = resolve_base_url(self.backend, base_url)
        self.embed_base_url = resolve_embed_base_url(self.backend, self.base_url)
        self.model_name = model_name or self._configured_model()
        self.tone = normalize_tone(tone or os.getenv("JOURNAL_TONE") or DEFAULT_TONE)
        self.length = normalize_length(
            length or os.getenv("JOURNAL_LENGTH") or DEFAULT_LENGTH
        )
        self.client = None
        self.embed_client = None
        self._embed_model_resolved = False
        self._embed_model_name = None

        try:
            if self.backend == "openai":
                api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
                self.client = OpenAICompatibleClient(
                    base_url=self.base_url,
                    api_key=api_key,
                    timeout=resolve_timeout(),
                )
                self.embed_client = self.client
                if self.embed_base_url != self.base_url:
                    embed_api_key = os.getenv("LLM_EMBED_API_KEY") or api_key
                    self.embed_client = OpenAICompatibleClient(
                        base_url=self.embed_base_url,
                        api_key=embed_api_key,
                        timeout=resolve_timeout(),
                    )
            else:
                self.client = ollama.Client()
                self.embed_client = self.client
            available_models = self._fetch_models()
        except Exception as e:
            if self.backend == "openai":
                raise Exception(
                    f"Failed to connect to local AI server at {self.base_url}: {e}. "
                    "Check that LM Studio, llama.cpp server, vLLM, LocalAI, or another "
                    "OpenAI-compatible server is running."
                ) from e
            raise Exception(
                f"Failed to connect to Ollama: {e}. "
                "Please ensure Ollama is running and has models installed."
            ) from e

        if not available_models:
            if self.backend == "openai":
                raise Exception(
                    f"No models available at {self.base_url}. Load a local model in your "
                    "server (for example LM Studio or llama.cpp) and refresh."
                )
            raise Exception(
                "No models available in Ollama. Pull one with: ollama pull gemma4"
            )

        self.model_name = self._resolve_model(self.model_name, available_models)

    def _configured_model(self):
        if self.backend == "openai":
            return os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or ""
        return os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)

    def _error_target(self):
        if self.backend == "openai":
            return f"local AI server ({self.base_url})"
        return "Ollama"

    def set_preferences(self, tone=None, length=None):
        """Update the voice and length preferences for future model calls."""
        if tone:
            self.tone = normalize_tone(tone)
        if length:
            self.length = normalize_length(length)
        return self

    def _preference_instruction(self):
        return preference_instruction(self.tone, self.length)

    @staticmethod
    def _resolve_model(requested, available_models):
        """Pick the requested model, or the closest installed fallback."""
        if not requested:
            return available_models[0]
        if requested in available_models:
            return requested

        requested_latest = f"{requested}:latest"
        if requested_latest in available_models:
            return requested_latest

        for candidate in FALLBACK_MODELS:
            if candidate in available_models:
                return candidate
            candidate_latest = f"{candidate}:latest"
            if candidate_latest in available_models:
                return candidate_latest
            for name in available_models:
                if name.startswith(f"{candidate}:"):
                    return name

        return available_models[0]

    def _fetch_models(self):
        if self.backend == "openai":
            return self.client.list_models()
        return _model_names_from_response(self.client.list())

    def _chat_structured(self, messages, model_cls, label, options):
        schema = model_cls.model_json_schema()
        if self.backend == "openai":
            content = self.client.chat_json(
                self.model_name,
                messages,
                schema=schema,
                label=label,
                options=options,
            )
            return self._parse_structured(content, model_cls, label)
        response = self.client.chat(
            model=self.model_name,
            messages=messages,
            format=schema,
            options=options,
        )
        return self._parse_structured(_response_content(response), model_cls, label)

    def _chat_text(self, messages, options):
        if self.backend == "openai":
            return self.client.chat_text(self.model_name, messages, options=options)
        response = self.client.chat(
            model=self.model_name,
            messages=messages,
            options=options,
        )
        return _response_content(response)

    def _chat_stream(self, messages, options):
        if self.backend == "openai":
            yield from self.client.stream_chat(self.model_name, messages, options=options)
            return
        stream = self.client.chat(
            model=self.model_name,
            messages=messages,
            stream=True,
            options=options,
        )
        for part in stream:
            content = _response_content(part)
            if content:
                yield content

    @staticmethod
    def _parse_structured(content, model_cls, label):
        text = (content or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)

        try:
            return model_cls.model_validate_json(text)
        except Exception:
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                try:
                    return model_cls.model_validate_json(text[start : end + 1])
                except Exception:
                    pass

        raise Exception(
            f"The local model returned a {label} that did not match the expected format. "
            "Try again or switch to a model with structured-output support."
        )

    def embedding_model_name(self):
        """Return the first installed embedding model, or None if none is available."""
        if self._embed_model_resolved:
            return self._embed_model_name
        self._embed_model_resolved = True

        if self.backend == "openai" and self.embed_client is not self.client:
            try:
                available = self.embed_client.list_models()
            except Exception:
                available = []
        else:
            available = self.get_available_models()
        configured = os.getenv("LLM_EMBED_MODEL") or os.getenv("OLLAMA_EMBED_MODEL")
        chosen = None

        if configured:
            if configured in available:
                chosen = configured
            elif f"{configured}:latest" in available:
                chosen = f"{configured}:latest"
            else:
                for name in available:
                    if name.startswith(f"{configured}:"):
                        chosen = name
                        break

        if chosen is None:
            for prefix in EMBED_MODEL_PREFIXES:
                for name in available:
                    if name.lower().startswith(prefix):
                        chosen = name
                        break
                if chosen:
                    break

        if chosen is None and configured and not available:
            chosen = configured

        self._embed_model_name = chosen
        return chosen

    def embed_text(self, text):
        """Return a local embedding vector for text, or None if unavailable."""
        model = self.embedding_model_name()
        if not model or not text or not text.strip():
            return None
        try:
            response = self.embed_client.embed(
                model=model, input=_embedding_input(model, text)
            )
            if isinstance(response, dict):
                embeddings = response.get("embeddings")
            else:
                embeddings = getattr(response, "embeddings", None)
            if embeddings:
                return [float(value) for value in embeddings[0]]
        except Exception:
            return None
        return None

    def analyze_entry(self, journal_entry, past_context=None):
        """Analyze journal entry and return a validated, structured reflection."""
        system_prompt = """You are a reflection companion grounded in CBT, ACT, and constructive-developmental ideas (including Robert Kegan's subject-object theory). You help people notice emotional themes, thinking patterns, and the perspectives they are inside of, without diagnosing or pathologizing them.

Return only a JSON object matching the provided schema. Guidelines:
- Be specific and grounded. Avoid clinical detachment and jargon.
- Follow the voice and length preferences below for prose fields and questions.
- Use short verbatim quotes or close paraphrases from the entry as evidence.
- Write narrative as a short first-person entry retelling what the writer explored, in their own voice. Keep their wording where possible and add no new facts.
- For patterns, use plain language (e.g. "all-or-nothing thinking") and pair each with a brief observation, not a criticism.
- Reframes should be believable and grounded in the entry, not forced positivity.
- Questions should invite curiosity, not interrogation.
- Offer one small, optional practice; never imply the user must do it.
- For development, offer a constructive-developmental lens in plain language: what the writer may be inside of (subject to), what they can already step back and look at (object), one growing edge that fits their current view, and one question. Never assign a stage, level, type, or diagnosis.
- Never diagnose, never claim to be a therapist, and never invent facts not in the entry.
- If earlier context is provided, you may connect to it for continuity, but never assume it applies to today.
- Set risk_level to "high" for explicit suicidal or self-harm content, "low" for indirect hopelessness, otherwise "none"."""

        system_prompt = f"{system_prompt}\n\n{self._preference_instruction()}"

        user_prompt = (
            "Please reflect on this journal entry and return the structured JSON analysis.\n\n"
            f"Journal entry:\n\"\"\"\n{journal_entry}\n\"\"\""
        )
        if past_context and past_context.strip():
            user_prompt += (
                "\n\nEarlier context for continuity (optional - do not assume it applies "
                f"today, but you may connect to it if relevant):\n{past_context.strip()}"
            )

        try:
            result = self._chat_structured(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model_cls=AnalysisResult,
                label="analysis",
                options={
                    "temperature": 0.4,
                    "top_p": 0.9,
                },
            )
        except Exception as e:
            raise Exception(
                f"Error analyzing entry with {self._error_target()}: {str(e)}"
            ) from e

        if detect_crisis_language(journal_entry):
            note = "The entry contains language that may indicate thoughts of self-harm."
            existing = result.risk_notes.strip()
            result.risk_level = "high"
            result.risk_notes = f"{existing} {note}".strip() if existing else note

        return result

    @staticmethod
    def _dialogue_transcript(journal_entry, turns):
        lines = [f"Journal entry:\n\"\"\"\n{journal_entry}\n\"\"\"", ""]
        if turns:
            lines.append("Dialogue so far:")
            for index, turn in enumerate(turns, 1):
                lines.append(f"Q{index}: {turn.get('question', '')}")
                lines.append(f"A{index}: {turn.get('answer', '')}")
        return "\n".join(lines).strip()

    def dive_question(self, journal_entry, turns=None):
        """Return one focused follow-up question for a pre-reflection dialogue."""
        turns = turns or []
        tone_line = TONE_STYLES[normalize_tone(self.tone)]
        system_prompt = (
            "You are a reflection companion guiding a short Socratic dialogue about a "
            "journal entry. Ask exactly one focused, open-ended question that helps the "
            "writer look at the situation from another angle, notice an assumption, or "
            "connect to what matters. Do not summarize, advise, or ask more than one "
            "question. Return only the question, in one or two sentences. "
            f"Voice: {tone_line}"
        )
        user_prompt = self._dialogue_transcript(journal_entry, turns)
        try:
            content = self._chat_text(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": 0.6, "top_p": 0.9},
            )
        except Exception as e:
            raise Exception(
                f"Error generating a follow-up question with {self._error_target()}: {str(e)}"
            ) from e
        question = _strip_plain_text(content)
        if not question:
            raise Exception("The local model returned an empty follow-up question.")
        return question

    def synthesize_reflection(self, journal_entry, turns=None):
        """Turn the entry and dialogue answers into an editable first-person entry."""
        turns = turns or []
        system_prompt = (
            "You turn a short reflective dialogue into one first-person journal entry in "
            "the writer's own voice. Keep their wording and facts; add nothing that was not "
            "in the entry or the dialogue. Return only the journal entry text with no "
            "heading, bullet list, or commentary.\n\n"
            f"{self._preference_instruction()}"
        )
        user_prompt = self._dialogue_transcript(journal_entry, turns)
        try:
            content = self._chat_text(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": 0.4, "top_p": 0.9},
            )
        except Exception as e:
            raise Exception(
                f"Error synthesizing the entry with {self._error_target()}: {str(e)}"
            ) from e
        synthesis = _strip_plain_text(content)
        if not synthesis:
            raise Exception("The local model returned an empty synthesized entry.")
        return synthesis

    @staticmethod
    def _conversation_system_prompt(response_style, tone=None, length=None):
        style_instruction = RESPONSE_STYLES.get(
            response_style, RESPONSE_STYLES["reframe"]
        )
        prefs = preference_instruction(tone, length)
        return (
            "You are continuing a supportive conversation about someone's journal entry. "
            "You have already shared an initial reflection. Maintain a grounded, "
            "non-judgmental stance, build on what was already discussed, and respond directly "
            "to the person's new question. Never diagnose or claim to be a therapist. "
            f"Style for this reply (focus and structure): {style_instruction} {prefs}"
        )

    @staticmethod
    def _build_conversation_messages(
        conversation_history, user_question, response_style, tone=None, length=None
    ):
        messages = [
            {
                "role": "system",
                "content": LLMAnalyzer._conversation_system_prompt(
                    response_style, tone=tone, length=length
                ),
            }
        ]

        entry = next(
            (m["content"] for m in conversation_history if m.get("type") == "user_entry"),
            None,
        )
        analysis = next(
            (m["content"] for m in conversation_history if m.get("type") == "analysis"),
            None,
        )

        if entry:
            messages.append(
                {"role": "user", "content": f"Here is my journal entry:\n\n{entry}"}
            )
        if analysis:
            messages.append(
                {
                    "role": "assistant",
                    "content": f"Here is the reflection I shared earlier:\n\n{analysis}",
                }
            )

        turns = [
            m
            for m in conversation_history
            if m.get("type") in ("user_question", "ai_response")
        ]
        for message in turns[-16:]:
            role = "user" if message["type"] == "user_question" else "assistant"
            messages.append({"role": role, "content": message["content"]})

        messages.append({"role": "user", "content": user_question})
        return messages

    def stream_conversation(self, conversation_history, user_question, response_style="reframe"):
        """Yield response chunks for a follow-up question using proper multi-turn messages."""
        messages = self._build_conversation_messages(
            conversation_history,
            user_question,
            response_style,
            tone=self.tone,
            length=self.length,
        )

        try:
            yield from self._chat_stream(
                messages,
                options={
                    "temperature": 0.7,
                    "top_p": 0.9,
                },
            )
        except Exception as e:
            raise Exception(
                f"Error continuing conversation with {self._error_target()}: {str(e)}"
            ) from e

    def continue_conversation(self, conversation_history, user_question, response_style="reframe"):
        """Return a complete follow-up response (non-streaming)."""
        messages = self._build_conversation_messages(
            conversation_history,
            user_question,
            response_style,
            tone=self.tone,
            length=self.length,
        )

        try:
            return self._chat_text(
                messages,
                options={
                    "temperature": 0.7,
                    "top_p": 0.9,
                },
            )
        except Exception as e:
            raise Exception(
                f"Error continuing conversation with {self._error_target()}: {str(e)}"
            ) from e

    def generate_weekly_review(self, entries):
        """Create a structured weekly reflection from recent entry records."""
        if not entries:
            raise Exception("No entries available for a weekly reflection.")

        blocks = []
        for item in entries:
            date_label = (item.get("created_at") or "")[:10]
            entry_text = (item.get("entry") or "").strip().replace("\n", " ")
            if len(entry_text) > 700:
                entry_text = entry_text[:700] + "…"
            lines = [f"Date: {date_label}"]
            if item.get("prompt"):
                lines.append(f"Prompt: {item['prompt']}")
            if item.get("mood"):
                lines.append(f"Mood check-in: {item['mood']}")
            lines.append(f"Entry: {entry_text}")
            if item.get("summary"):
                lines.append(f"Reflection summary: {item['summary']}")
            if item.get("micro_practice"):
                lines.append(f"Small practice: {item['micro_practice']}")
            if item.get("practice_status"):
                lines.append(f"Practice follow-up: {item['practice_status']}")
            blocks.append("\n".join(lines))

        system_prompt = """You are a grounded reflection companion preparing a weekly review from the user's local journal entries. Return only a JSON object matching the schema.

Guidelines:
- Notice recurring themes and patterns without judgment or diagnosis.
- Highlight moments, strengths, or practices that seemed to help.
- Be specific to the entries; never invent details.
- Offer one optional question or small experiment for the coming week.
- Keep the tone hopeful without forced positivity."""

        system_prompt = f"{system_prompt}\n\n{self._preference_instruction()}"

        user_prompt = (
            "Please create a weekly reflection from these entries:\n\n"
            + "\n\n---\n\n".join(blocks)
        )

        try:
            return self._chat_structured(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model_cls=WeeklyReview,
                label="weekly_reflection",
                options={
                    "temperature": 0.5,
                    "top_p": 0.9,
                },
            )
        except Exception as e:
            raise Exception(
                f"Error generating weekly reflection with {self._error_target()}: {str(e)}"
            ) from e

    def get_available_models(self):
        """Get the list of models offered by the configured local endpoint."""
        try:
            return self._fetch_models()
        except Exception:
            return []
