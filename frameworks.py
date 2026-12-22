"""
Guided reflection frameworks for Mindful Journal.

Each framework is a small set of prompts that compose into one readable entry
for analysis, export, and optional local memory.
"""

FRAMEWORKS = {
    "free": {
        "label": "Free write",
        "tagline": "One open page, one prompt.",
        "description": "Follow today's prompt or write whatever is on your mind.",
        "fields": [],
    },
    "thought_record": {
        "label": "Thought record",
        "tagline": "Slow down a sticky thought.",
        "description": (
            "A CBT-inspired way to look at a moment, the thought that hooked you, "
            "and a more balanced view."
        ),
        "fields": [
            {
                "key": "situation",
                "label": "What happened?",
                "placeholder": "A moment from today or this week...",
                "height": 96,
                "required": True,
            },
            {
                "key": "thought",
                "label": "What went through your mind?",
                "placeholder": "The thought or assumption that hooked you...",
                "height": 96,
                "required": True,
            },
            {
                "key": "feelings",
                "label": "What did you feel, in body and emotion?",
                "placeholder": "Anxious, tight chest, restless...",
                "height": 84,
                "required": False,
            },
            {
                "key": "evidence",
                "label": "What supports this thought, and what doesn't?",
                "placeholder": "Facts on both sides...",
                "height": 112,
                "required": False,
            },
            {
                "key": "balanced",
                "label": "A more balanced way to see it",
                "placeholder": "Optional: a believable alternative, not forced positivity...",
                "height": 96,
                "required": False,
            },
        ],
    },
    "values_check": {
        "label": "Values check-in",
        "tagline": "Notice what matters and one small step toward it.",
        "description": (
            "An ACT-inspired check-in on values, what pulled you toward them, "
            "and what got in the way."
        ),
        "fields": [
            {
                "key": "values",
                "label": "What matters to you right now?",
                "placeholder": "Connection, honesty, rest, craft, courage...",
                "height": 90,
                "required": True,
            },
            {
                "key": "toward",
                "label": "When did you move toward that this week?",
                "placeholder": "A moment, however small...",
                "height": 96,
                "required": False,
            },
            {
                "key": "away",
                "label": "What pulled you away?",
                "placeholder": "Habits, worries, distractions, circumstances...",
                "height": 90,
                "required": False,
            },
            {
                "key": "step",
                "label": "One small step toward what matters",
                "placeholder": "Optional: small and doable...",
                "height": 90,
                "required": False,
            },
        ],
    },
    "evening_review": {
        "label": "Evening review",
        "tagline": "Close the day.",
        "description": (
            "A short end-of-day review to notice what happened, what mattered, "
            "and what to carry forward."
        ),
        "fields": [
            {
                "key": "went_well",
                "label": "What went well today?",
                "placeholder": "Small wins count...",
                "height": 90,
                "required": True,
            },
            {
                "key": "hard",
                "label": "What was hard?",
                "placeholder": "Name it plainly, without judgment...",
                "height": 90,
                "required": False,
            },
            {
                "key": "noticed",
                "label": "What did you notice or learn?",
                "placeholder": "About the day, other people, or yourself...",
                "height": 90,
                "required": False,
            },
            {
                "key": "carry",
                "label": "What do you want to carry into tomorrow?",
                "placeholder": "A reminder, a small intention, permission to rest...",
                "height": 90,
                "required": False,
            },
        ],
    },
    "immunity_to_change": {
        "label": "Immunity to change",
        "tagline": "See what protects a pattern you want to change.",
        "description": (
            "A Kegan and Lahey-informed map: an improvement goal, the behaviors that "
            "work against it, the hidden commitments that protect you, and one "
            "assumption to test."
        ),
        "fields": [
            {
                "key": "goal",
                "label": "What do you want to get better at?",
                "placeholder": "A change you have tried before...",
                "height": 90,
                "required": True,
            },
            {
                "key": "contrary",
                "label": "What do you do instead?",
                "placeholder": "The behaviors or omissions that work against the goal...",
                "height": 96,
                "required": True,
            },
            {
                "key": "competing",
                "label": "What might you be protecting by keeping things as they are?",
                "placeholder": "If you changed, what unpleasant outcome might you be preventing?",
                "height": 96,
                "required": False,
            },
            {
                "key": "assumption",
                "label": "What big assumption holds that commitment in place?",
                "placeholder": "An 'if I ..., then ...' belief...",
                "height": 96,
                "required": False,
            },
            {
                "key": "test",
                "label": "One small test of that assumption",
                "placeholder": "Something safe and doable this week...",
                "height": 90,
                "required": False,
            },
        ],
    },
    "perspective_shift": {
        "label": "Perspective shift",
        "tagline": "Step back from what you are inside of.",
        "description": (
            "A constructive-developmental check-in grounded in Kegan's subject-object "
            "theory: notice what you are embedded in, what you can take a wider view of, "
            "and one stretch that fits."
        ),
        "fields": [
            {
                "key": "inside",
                "label": "What are you inside of right now?",
                "placeholder": "The story, mood, or reaction that has you...",
                "height": 96,
                "required": True,
            },
            {
                "key": "loyalty",
                "label": "What might it be protecting or keeping you loyal to?",
                "placeholder": "An expectation, role, belief, or relationship...",
                "height": 96,
                "required": False,
            },
            {
                "key": "wider",
                "label": "What can you see when you step back?",
                "placeholder": "A broader view, another person's perspective, or both at once...",
                "height": 96,
                "required": False,
            },
            {
                "key": "stretch",
                "label": "One small stretch from that wider view",
                "placeholder": "A question, conversation, or choice that widens your view...",
                "height": 90,
                "required": False,
            },
        ],
    },
}

FRAMEWORK_LABELS = {key: value["label"] for key, value in FRAMEWORKS.items()}


def get_framework(key):
    return FRAMEWORKS.get(key, FRAMEWORKS["free"])


def field_widget_key(framework_key, field_key):
    return f"fw_{framework_key}_{field_key}"


def compose_entry(framework_key, values):
    """Combine guided field values into a readable journal entry."""
    framework = get_framework(framework_key)
    lines = []
    for field in framework["fields"]:
        value = (values.get(field["key"]) or "").strip()
        if value:
            lines.append(f"{field['label']}\n{value}")
    if not lines:
        return ""
    return f"{framework['label']}\n\n" + "\n\n".join(lines)


def has_required_fields(framework_key, values):
    framework = get_framework(framework_key)
    required = [
        field["key"] for field in framework["fields"] if field.get("required")
    ]
    if not required:
        return True
    return all((values.get(key) or "").strip() for key in required)


def framework_prompt_text(framework_key):
    framework = get_framework(framework_key)
    if framework_key == "free":
        return ""
    return f"Guided: {framework['label']}"


def framework_key_from_prompt(prompt):
    """Recover a guided format key from a stored prompt label."""
    if not prompt:
        return "free"
    for key, framework in FRAMEWORKS.items():
        if key != "free" and prompt == f"Guided: {framework['label']}":
            return key
    return "free"
