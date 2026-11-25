# Generating the stories (interactive Claude session)

Stories and neutral dialogues are generated in an interactive Claude Code session on Jorge's subscription, with the paper's own prompts (Appendix 6.5, in `src/emotion_vectors/paper.py`). Start the session in this repo.

## What to produce

- **Emotion stories:** 20 emotions × 100 topics, one reply per (emotion, topic), each reply holding 5 stories separated by `<NEW STORY>` lines. 2,000 replies, 10,000 stories.
- **Neutral dialogues:** 100 topics, one reply each holding 2 dialogues separated by `<NEW DIALOGUE>`. 200 dialogues. (The paper doesn't say how many it used.)

## Rules for the generating session

1. Get each prompt from the script, never retype it:
   - `uv run python -m emotion_vectors.stories prompt <emotion> <topic_index>`
   - `uv run python -m emotion_vectors.stories neutral-prompt <topic_index>`
2. Answer each prompt as a fresh, independent request (a subagent per prompt or per small batch works well). Don't let one reply see another: the paper's stories were separate generations, and a shared context makes stories repeat each other.
3. Save each reply **verbatim** to:
   - `data/raw/stories/<emotion>/<topic_index:03d>.txt`
   - `data/raw/neutral/<topic_index:03d>.txt`
4. Don't edit replies afterwards. If `build` flags a reply (wrong count, emotion word used), regenerate that one reply from scratch and overwrite it, and note it in `data/raw/REGENERATED.md`.
5. Record which model generated the data (e.g. "Claude Opus 5.5 via Claude Code, 2026-11-21") in `data/raw/MODEL.md`. The paper used a Claude model too; the exact generator is a known difference.

## Checking progress

- `uv run python -m emotion_vectors.stories status`: replies saved per emotion.
- `uv run python -m emotion_vectors.stories build`: writes `data/stories/<emotion>.jsonl` and `neutral.jsonl`, and lists problems.

## Suggested order

Do two emotions first (desperate and calm, all 100 topics) plus the neutral set, then run extraction on those before generating the other 18. That catches problems early and costs little.
