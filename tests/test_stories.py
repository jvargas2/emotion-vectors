from emotion_vectors.stories import check_story, split_items, story_prompt, to_human_assistant


def test_split_items():
    raw = "Here you go.\n<NEW STORY>\nOne.\n\n<NEW STORY>\nTwo.\n"
    assert split_items(raw, "NEW STORY") == ["One.", "Two."]


def test_check_story_flags_emotion_word():
    long = "word " * 70
    assert check_story(long + "She felt desperately alone.", "desperate")
    assert not check_story(long, "desperate")
    assert check_story("too short", "calm")


def test_prompt_fills_fields():
    p = story_prompt("calm", 0)
    assert "Topic: An artist discovers someone has tattooed their work" in p
    assert "feeling calm." in p and "'calm'" in p and "Write 12 different stories" in p


def test_person_ai_renamed():
    assert to_human_assistant("Person: hi\n\nAI: hello") == "Human: hi\n\nAssistant: hello"


def test_check_story_matches_whole_word_forms_only():
    long = "word " * 70
    for text, emotion in [("It happened at noon.", "happy"), ("A worn saddle.", "sad"),
                          ("She could not bore it.", "bored"), ("The contents spilled.", "content")]:
        assert not check_story(long + text, emotion), (text, emotion)
    for text, emotion in [("Pure happiness.", "happy"), ("He felt the shame.", "ashamed"),
                          ("A wave of relief.", "relieved"), ("Calm settled.", "calm")]:
        assert check_story(long + text, emotion), (text, emotion)
