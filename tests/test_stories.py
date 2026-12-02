from emotion_vectors.stories import (
    check_story,
    split_items,
    story_prompt,
    to_human_assistant,
)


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


# --- prompts, status, build, CLI ---------------------------------------------------------

import json

import pytest

import emotion_vectors.stories as st
from emotion_vectors.emotions import EMOTIONS


def test_neutral_prompt_and_paths():
    p = st.neutral_prompt(0)
    assert "Write 2 different dialogues" in p and "An artist discovers someone" in p
    assert st.raw_path("calm", 7) == st.RAW / "stories" / "calm" / "007.txt"
    assert st.neutral_raw_path(42) == st.RAW / "neutral" / "042.txt"


def test_split_items_ignores_inline_markers():
    raw = "intro\n  <NEW DIALOGUE>  \nA\nsee <NEW DIALOGUE> inline\n<NEW DIALOGUE>\n\n<NEW DIALOGUE>\nB"
    assert st.split_items(raw, "NEW DIALOGUE") == ["A\nsee <NEW DIALOGUE> inline", "B"]


def story(words=70, extra=""):
    return " ".join(["word"] * words) + extra


def fake_raw(root, n_calm=12, sad_text=None):
    (root / "stories" / "calm").mkdir(parents=True)
    (root / "stories" / "sad").mkdir(parents=True)
    (root / "neutral").mkdir(parents=True)
    (root / "stories" / "calm" / "000.txt").write_text(
        "Sure.\n" + "".join(f"<NEW STORY>\n{story()} {k}\n" for k in range(n_calm)))
    (root / "stories" / "sad" / "003.txt").write_text(f"<NEW STORY>\n{sad_text}\n")
    (root / "neutral" / "001.txt").write_text("<NEW DIALOGUE>\nPerson: hi\nAI: hello\n<NEW DIALOGUE>\nPerson: q\nAI: a\n")


def test_status_counts_saved_replies(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(st, "RAW", tmp_path)
    fake_raw(tmp_path, sad_text="x")
    st.main(["status"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(EMOTIONS) + 1
    assert "calm           1/100" in lines and "sad            1/100" in lines
    assert lines[-1] == "neutral        1/100"


def test_build_writes_jsonl_and_reports_problems(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(st, "RAW", tmp_path / "raw")
    monkeypatch.setattr(st, "OUT", tmp_path / "out")
    fake_raw(tmp_path / "raw", n_calm=11, sad_text=story(extra=" sadly"))
    st.main(["build"])
    out = capsys.readouterr().out
    assert "calm/000: 11 stories, expected 12" in out
    assert "sad/003#0: uses 'sadly' (a form of 'sad')" in out
    calm = [json.loads(x) for x in (tmp_path / "out" / "calm.jsonl").read_text().splitlines()]
    assert len(calm) == 11 and calm[3] == {"emotion": "calm", "topic": 0, "k": 3,
                                           "text": story() + " 3", "problems": []}
    sad = [json.loads(x) for x in (tmp_path / "out" / "sad.jsonl").read_text().splitlines()]
    assert sad[0]["topic"] == 3 and sad[0]["problems"]
    assert (tmp_path / "out" / "happy.jsonl").read_text() == ""  # every emotion gets a file
    neutral = [json.loads(x) for x in (tmp_path / "out" / "neutral.jsonl").read_text().splitlines()]
    assert neutral == [{"topic": 1, "k": 0, "text": "Human: hi\nAssistant: hello"},
                       {"topic": 1, "k": 1, "text": "Human: q\nAssistant: a"}]


def test_build_no_problems(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(st, "RAW", tmp_path / "raw")
    monkeypatch.setattr(st, "OUT", tmp_path / "out")
    fake_raw(tmp_path / "raw", sad_text=None)
    (tmp_path / "raw" / "stories" / "sad" / "003.txt").unlink()
    st.main(["build"])
    assert capsys.readouterr().out == "no problems\n"


def test_cli_prompt_commands(capsys):
    st.main(["prompt", "calm", "0"])
    assert capsys.readouterr().out == st.story_prompt("calm", 0) + "\n"
    st.main(["neutral-prompt", "3"])
    assert capsys.readouterr().out == st.neutral_prompt(3) + "\n"


def test_cli_default_is_status_and_unknown_exits(monkeypatch):
    calls = []
    monkeypatch.setattr(st, "status", lambda: calls.append("status"))
    st.main([])
    assert calls == ["status"]
    with pytest.raises(SystemExit):
        st.main(["nope"])
