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


def test_framework_registry_has_expected_modes():
    assert list(FRAMEWORKS) == [
        "free",
        "thought_record",
        "values_check",
        "evening_review",
        "immunity_to_change",
        "perspective_shift",
    ]
    assert FRAMEWORK_LABELS["thought_record"] == "Thought record"
    assert FRAMEWORK_LABELS["immunity_to_change"] == "Immunity to change"
    assert FRAMEWORK_LABELS["perspective_shift"] == "Perspective shift"
    assert FRAMEWORKS["free"]["fields"] == []
    for key, framework in FRAMEWORKS.items():
        if key != "free":
            assert framework["fields"]
            assert framework["description"]
            keys = [field["key"] for field in framework["fields"]]
            assert len(keys) == len(set(keys))


def test_widget_keys_are_unique_per_framework_field():
    keys = [
        field_widget_key(framework_key, field["key"])
        for framework_key, framework in FRAMEWORKS.items()
        for field in framework["fields"]
    ]
    assert len(keys) == len(set(keys))


def test_compose_entry_and_required_field_validation():
    values = {
        "situation": "My manager moved our 1:1.",
        "thought": "She thinks I am slacking.",
        "feelings": "",
        "evidence": "She also thanked me last week.",
        "balanced": "",
    }
    assert has_required_fields("thought_record", values)
    assert not has_required_fields("thought_record", {"situation": "Only one"})
    composed = compose_entry("thought_record", values)
    assert composed.startswith("Thought record\n\n")
    assert "What happened?\nMy manager moved our 1:1." in composed
    assert "What went through your mind?\nShe thinks I am slacking." in composed
    assert "What did you feel" not in composed
    assert compose_entry("thought_record", {}) == ""


def test_free_write_falls_back_and_has_no_prompt_text():
    assert get_framework("unknown")["label"] == "Free write"
    assert framework_prompt_text("free") == ""
    assert framework_prompt_text("values_check") == "Guided: Values check-in"
    assert framework_prompt_text("immunity_to_change") == "Guided: Immunity to change"
    assert has_required_fields("free", {})


def test_immunity_to_change_and_perspective_shift_compose():
    values = {
        "goal": "I want to speak up in meetings.",
        "contrary": "I stay quiet and draft replies I never send.",
        "competing": "I might look unprepared or be rejected.",
        "assumption": "If I speak up, people will think I do not know my job.",
        "test": "Ask one clarifying question in Monday's standup.",
    }
    assert has_required_fields("immunity_to_change", values)
    assert not has_required_fields("immunity_to_change", {"goal": "Only a goal"})
    composed = compose_entry("immunity_to_change", values)
    assert composed.startswith("Immunity to change\n\n")
    assert "What do you do instead?" in composed
    assert "One small test of that assumption" in composed

    perspective_values = {
        "inside": "I am inside the story that I am behind everyone.",
        "loyalty": "My family valued being modest.",
        "wider": "I can see that people rarely compare me to others.",
        "stretch": "Share one draft with a trusted colleague.",
    }
    assert has_required_fields("perspective_shift", perspective_values)
    composed_perspective = compose_entry("perspective_shift", perspective_values)
    assert composed_perspective.startswith("Perspective shift\n\n")
    assert "What are you inside of right now?" in composed_perspective


def test_framework_key_from_prompt_round_trip():
    assert framework_key_from_prompt("") == "free"
    assert framework_key_from_prompt("What worried you?") == "free"
    for key in ("thought_record", "values_check", "perspective_shift"):
        assert framework_key_from_prompt(framework_prompt_text(key)) == key
