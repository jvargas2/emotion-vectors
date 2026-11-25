"""Story generation bookkeeping: prompts out, raw replies in, JSONL + checks.

Generation itself happens in an interactive Claude session (see GENERATING.md): for each
(emotion, topic) the session sends the paper's prompt and saves the reply verbatim to
data/raw/stories/<emotion>/<topic_index:03d>.txt. This module builds the prompts, parses
the replies and checks them.

    uv run python -m emotion_vectors.stories prompt desperate 0
    uv run python -m emotion_vectors.stories status
    uv run python -m emotion_vectors.stories build
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from .emotions import EMOTION_FORMS, EMOTIONS, STORIES_PER_PAIR, TOPICS
from .paper import NEUTRAL_DIALOGUE_PROMPT, STORY_PROMPT

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "stories"

NEUTRAL_PER_TOPIC = 2  # paper doesn't say how many; 200 neutral dialogues


def story_prompt(emotion: str, topic_idx: int, n: int = STORIES_PER_PAIR) -> str:
    return STORY_PROMPT.format(n_stories=n, topic=TOPICS[topic_idx], emotion=emotion)


def neutral_prompt(topic_idx: int, n: int = NEUTRAL_PER_TOPIC) -> str:
    return NEUTRAL_DIALOGUE_PROMPT.format(n_stories=n, topic=TOPICS[topic_idx])


def split_items(raw: str, marker: str) -> list[str]:
    parts = re.split(rf"^\s*<{marker}>\s*$", raw, flags=re.M)
    return [p.strip() for p in parts[1:] if p.strip()]


def raw_path(emotion: str, topic_idx: int) -> Path:
    return RAW / "stories" / emotion / f"{topic_idx:03d}.txt"


def neutral_raw_path(topic_idx: int) -> Path:
    return RAW / "neutral" / f"{topic_idx:03d}.txt"


def check_story(text: str, emotion: str) -> list[str]:
    """Problems with one story. The paper forbids the emotion word (and synonyms; we only
    check the word forms in EMOTION_FORMS, as whole words)."""
    problems = []
    forms = EMOTION_FORMS.get(emotion, [emotion])
    hit = re.search(rf"\b({'|'.join(map(re.escape, forms))})\b", text, flags=re.I)
    if hit:
        problems.append(f"uses '{hit.group(0)}' (a form of '{emotion}')")
    if len(text.split()) < 60:
        problems.append("shorter than 60 words (the 50-token cutoff leaves little)")
    return problems


def status() -> None:
    done = {e: sum(raw_path(e, t).exists() for t in range(len(TOPICS))) for e in EMOTIONS}
    neutral = sum(neutral_raw_path(t).exists() for t in range(len(TOPICS)))
    for e, n in done.items():
        print(f"{e:12s} {n:3d}/100")
    print(f"{'neutral':12s} {neutral:3d}/100")


def to_human_assistant(dialogue: str) -> str:
    dialogue = re.sub(r"^Person:", "Human:", dialogue, flags=re.M)
    return re.sub(r"^AI:", "Assistant:", dialogue, flags=re.M)


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = []
    for e in EMOTIONS:
        rows = []
        for t in range(len(TOPICS)):
            p = raw_path(e, t)
            if not p.exists():
                continue
            items = split_items(p.read_text(), "NEW STORY")
            if len(items) != STORIES_PER_PAIR:
                report.append(f"{e}/{t:03d}: {len(items)} stories, expected {STORIES_PER_PAIR}")
            for k, text in enumerate(items):
                probs = check_story(text, e)
                if probs:
                    report.append(f"{e}/{t:03d}#{k}: {'; '.join(probs)}")
                rows.append({"emotion": e, "topic": t, "k": k, "text": text, "problems": probs})
        with (OUT / f"{e}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    rows = []
    for t in range(len(TOPICS)):
        p = neutral_raw_path(t)
        if p.exists():
            for k, d in enumerate(split_items(p.read_text(), "NEW DIALOGUE")):
                rows.append({"topic": t, "k": k, "text": to_human_assistant(d)})
    with (OUT / "neutral.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("\n".join(report) or "no problems")


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "status"
    if cmd == "prompt":
        print(story_prompt(argv[1], int(argv[2])))
    elif cmd == "neutral-prompt":
        print(neutral_prompt(int(argv[1])))
    elif cmd == "status":
        status()
    elif cmd == "build":
        build()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
