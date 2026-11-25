# Story set v1 (5 stories per reply), the week-1 one-pager's data

The first emotion-story set, generated 2026-11-22 to 2026-11-24 and replaced by v2 (12 one-paragraph stories per reply, closer to the paper). Kept here as its own dataset, not just in git history.

- **What:** 20 emotions × 100 topics, one reply per (emotion, topic) with 5 stories each (`raw/stories/<emotion>/<topic>.txt`), about 1,200–1,900 words per reply, so stories are mostly several paragraphs long (the paper's were "roughly one paragraph").
- **Generator:** Claude Opus 5.5 via bare `claude -p` calls, paper prompt with `n_stories=5` (`raw/MODEL.md`).
- **Regenerations and checker false positives:** `raw/REGENERATED.md`.
- **Neutral dialogues** are not part of this folder: `data/raw/neutral/` is shared by v1 and v2.

## Link to the week-1 one-pager

The one-pager (`personal-brain/Career/Learning/BlueDot Technical AI Safety Project/One-pager facts.md`, `One-pager.pdf`) was built from this set while it was still growing: desperate and calm at 100 topics, the other 18 emotions at topics 0–9 (commit `d9c7b02`). The other 18 emotions' topics 10–99 were added afterwards (through commit `f7d4da6`).

To rebuild the one-pager's inputs, check out `d9c7b02` and run `uv run python -m emotion_vectors.stories build` (it reads `data/raw/stories/` at that commit).
