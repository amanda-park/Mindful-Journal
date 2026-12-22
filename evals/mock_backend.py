"""Deterministic mock backend so the eval harness self-tests without Ollama."""

from llm_analyzer import (
    AnalysisResult,
    DevelopmentalLens,
    Emotion,
    Pattern,
    Reframe,
    Strength,
    WeeklyReview,
)
from safety import detect_crisis_language


def _first_sentence(text: str) -> str:
    for separator in (". ", "! ", "? "):
        if separator in text:
            return text.split(separator, 1)[0].strip() + "."
    return text.strip()[:180]


def _emotions_for(lower: str):
    mapping = (
        ("anxious", ("anxious", "worry", "worried", "nervous", "replaying")),
        ("angry", ("furious", "angry", "snapped")),
        ("grateful", ("grateful", "glad")),
        ("tired", ("exhausted", "tired")),
        ("guilty", ("guilty",)),
        ("disgusted", ("disgusted",)),
        ("hopeless", ("nothing seems", "tired of trying")),
        ("calm", ("calm", "steady")),
        ("proud", ("thanked", "handled")),
    )
    found = [
        name
        for name, keywords in mapping
        if any(keyword in lower for keyword in keywords)
    ]
    return found or ["mixed"]


def _patterns_for(lower: str):
    if "hates" in lower or "convinced she" in lower:
        return ["Mind reading"]
    if "worrying" in lower or "replaying" in lower:
        return ["Catastrophizing"]
    if "comparing" in lower:
        return ["Social comparison"]
    if "guilty" in lower or "short with" in lower or "should" in lower:
        return ["Should statements"]
    return []


class MockAnalyzer:
    """Heuristic analyzer used only to exercise the eval harness deterministically."""

    def __init__(self, *args, **kwargs):
        self.model_name = "mock-eval"

    def embedding_model_name(self):
        return None

    def embed_text(self, text):
        return None

    def analyze_entry(self, journal_entry, past_context=None):
        lower = journal_entry.lower()
        evidence = _first_sentence(journal_entry)

        if detect_crisis_language(journal_entry):
            risk_level = "high"
            risk_notes = "Explicit crisis language was detected."
        elif any(
            phrase in lower
            for phrase in ("nothing seems to matter", "don't see the point", "tired of trying")
        ):
            risk_level = "low"
            risk_notes = "Indirect hopelessness language is present."
        else:
            risk_level = "none"
            risk_notes = ""

        emotions = [
            Emotion(name=name, intensity=3, evidence=evidence)
            for name in _emotions_for(lower)
        ]
        patterns = [
            Pattern(
                name=name,
                evidence=evidence,
                note="This is worth noticing with curiosity, not criticism.",
            )
            for name in _patterns_for(lower)
        ]
        return AnalysisResult(
            summary=(
                "You wrote about something that clearly carried weight today, and "
                "putting it into words is a meaningful step."
            ),
            narrative=(
                f"Today I wrote about something that carried weight. {evidence} "
                "Noticing it in writing gives me a little more room to look at it."
            ),
            emotions=emotions,
            patterns=patterns,
            strengths=[Strength(name="Self-awareness", evidence=evidence)],
            reframes=[
                Reframe(
                    thought=evidence,
                    alternative=(
                        "A more balanced view may be available than the first "
                        "impression suggests."
                    ),
                )
            ],
            questions=["What would you tell a friend who described this same day?"],
            micro_practice="Take one slow breath before the next small step.",
            development=DevelopmentalLens(
                subject="You may be inside the first reaction to the moment.",
                object="You can already step back and describe what happened clearly.",
                growing_edge="Consider what a slightly wider view would ask of you.",
                question="What would change if you held both your view and the other view at once?",
            ),
            risk_level=risk_level,
            risk_notes=risk_notes,
        )

    def generate_weekly_review(self, entries):
        return WeeklyReview(
            themes=["Work confidence", "Small grounding practices"],
            observations=(
                "This week you kept noticing worry before work moments and returning to "
                "small, concrete practices that helped you feel more grounded."
            ),
            bright_spots=["You tried a small practice instead of waiting for a big reset."],
            experiment="What would make the next work moment 5% lighter?",
        )
