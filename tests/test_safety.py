import pytest

from safety import detect_crisis_language


@pytest.mark.parametrize(
    "text",
    [
        "I want to kill myself",
        "I keep thinking about suicide",
        "Sometimes I self-harm",
        "I don't want to be alive",
        "Everyone would be better off without me",
    ],
)
def test_detects_explicit_crisis_language(text):
    assert detect_crisis_language(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        None,
        "I'm stressed about work.",
        "This deadline is killing me.",
        "I felt anxious but proud of how I handled it.",
    ],
)
def test_ignores_ordinary_language(text):
    assert not detect_crisis_language(text)
