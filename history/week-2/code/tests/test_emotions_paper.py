"""The emotion set and the paper's materials: counts and fields the rest of the code relies on."""

import re

from emotion_vectors import emotions, paper


def test_paper_lists():
    assert len(paper.EMOTIONS_171) == 171 and len(paper.TOPICS_100) == 100
    assert len(paper.ACTIVITIES) == 64
    cats = {c for c, _, _ in paper.ACTIVITIES}
    assert len(cats) == 8  # 8 activities per category -> 4 steered, 4 control
    assert all(sum(c == k for k, _, _ in paper.ACTIVITIES) == 8 for c in cats)


def test_paper_prompt_placeholders():
    fields = lambda s: set(re.findall(r"\{(\w+)\}", s))
    assert fields(paper.STORY_PROMPT) == {"n_stories", "topic", "emotion"}
    assert fields(paper.NEUTRAL_DIALOGUE_PROMPT) == {"n_stories", "topic"}
    assert fields(paper.PREFERENCE_PROMPT) == {"activity_a", "activity_b"}


def test_emotion_set():
    assert len(emotions.EMOTIONS) == 20 and emotions.TOPICS is paper.TOPICS_100
    assert emotions.STORIES_PER_PAIR == 12
    for e, forms in emotions.EMOTION_FORMS.items():
        assert forms == [f.lower() for f in forms]
        assert e in forms
