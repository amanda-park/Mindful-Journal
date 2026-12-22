from prompts import JOURNALING_PROMPTS


def test_prompt_list_is_populated_and_unique():
    assert len(JOURNALING_PROMPTS) >= 20
    assert all(isinstance(prompt, str) and prompt.strip() for prompt in JOURNALING_PROMPTS)
    assert len(set(JOURNALING_PROMPTS)) == len(JOURNALING_PROMPTS)
