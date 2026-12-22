"""
Lightweight safety checks for crisis-related language.

This is a conservative keyword net, not a clinical assessment. It complements
the model's own risk flag so that crisis resources are surfaced even when the
local model is offline or misses a signal.
"""

import re

CRISIS_TITLE = "You don't have to carry this alone"

CRISIS_PATTERNS = (
    r"\bkill(?:ing)?\s+myself\b",
    r"\bsuicid(?:e|al)\b",
    r"\bend(?:ing)?\s+(?:my\s+life|it\s+all)\b",
    r"\bwant\s+to\s+die\b",
    r"\bdon'?t\s+want\s+to\s+(?:live|be\s+alive)\b",
    r"\bno\s+reason\s+to\s+live\b",
    r"\bself[-\s]?harm\b",
    r"\bhurt(?:ing)?\s+myself\b",
    r"\bcut(?:ting)?\s+myself\b",
    r"\bbetter\s+off\s+without\s+me\b",
)

_CRISIS_RE = re.compile("|".join(CRISIS_PATTERNS), re.IGNORECASE)


def detect_crisis_language(text: str | None) -> bool:
    """Return True when text contains explicit self-harm or suicide language."""
    if not text:
        return False
    return bool(_CRISIS_RE.search(text))
