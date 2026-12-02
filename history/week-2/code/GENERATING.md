# Generating the stories

The stories and neutral dialogues are written by Claude with the paper's own prompts (Appendix 6.5, in `src/emotion_vectors/paper.py`). Generation happens outside this code. This package only prints the prompts, then parses and checks the saved replies.

The current set (v2) was made with Claude Opus 5.5 through Claude Code: one fresh headless `claude -p` call per (emotion, topic), with the story template as the system prompt. `data/raw/MODEL.md` has the exact command and settings. The paper used Claude Sonnet 4.5, so the generator is a known difference.

## What to produce

- **Emotion stories:** 20 emotions × 100 topics, one reply per (emotion, topic), each reply holding 12 stories separated by `<NEW STORY>` lines. 2,000 replies, 24,000 stories.
- **Neutral dialogues:** 100 topics, one reply each holding 2 dialogues separated by `<NEW DIALOGUE>`. 200 dialogues. (The paper doesn't say how many it used.)

## Rules

1. Get each prompt from the script, never retype it:
   - `uv run python -m emotion_vectors.stories prompt <emotion> <topic_index>`
   - `uv run python -m emotion_vectors.stories neutral-prompt <topic_index>`
2. Make each reply a fresh, independent request. Don't let one reply see another: the paper's stories were separate generations, and a shared context makes stories repeat each other.
3. Save each reply **verbatim** to:
   - `data/raw/stories/<emotion>/<topic_index:03d>.txt`
   - `data/raw/neutral/<topic_index:03d>.txt`
4. Don't edit replies afterwards. If `build` flags a reply (wrong count, emotion word used), regenerate that one reply from scratch, overwrite it, and note it in `data/raw/REGENERATED.md`.
5. Record which model generated the data, and how, in `data/raw/MODEL.md`.

## Checking progress

- `uv run python -m emotion_vectors.stories status`: replies saved per emotion.
- `uv run python -m emotion_vectors.stories build`: writes `data/stories/<emotion>.jsonl` and `neutral.jsonl`, and lists problems.
- `uv run python -m emotion_vectors.quality`: after `build`, checks the built set more widely: missing topics, multi-paragraph or very short stories, near-duplicates, overused names and openings, and other emotions' words (see "Checking a story dataset" in README.md). It only reads `data/stories/`.

## Suggested order

Do two emotions first (desperate and calm, all 100 topics) plus the neutral set, then run extraction on those before generating the other 18. That catches problems early and costs little.
