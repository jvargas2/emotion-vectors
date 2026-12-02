# Week 1 (2026-11-20 to 11-24)

First results on Gemma-4-E4B, summarized in `One-pager.pdf`.

- **Code:** `code/` is the repository at commit `2c3c44f` (2026-11-24), the last code change before story set v2. It's unchanged in later commits up to `f7d4da6`, from which it was copied.
- **Stories:** set v1, 5 stories per reply (now `data/v1/`). The vectors in `results/vectors.npz` were built while the set was still growing: desperate and calm with all 100 topics, the other 18 emotions with topics 0–9 (50 stories each), as at commit `d9c7b02`.
- **Results:**
  - Test A: `results/valence*.json`.
  - Test B: `results/preference/`. `steering_chat_L14-22.json` is the live-layer run on the one-pager.
  - Test C: `results/impossible/`. `*_n26_*` are the one-pager's runs; `oneoff_desperate+0.1_L14-22_n26_s0.partial.jsonl` is the stopped run whose outputs broke down.
  - Run logs: `results/live/`, `results/overnight/`, `results/calib/`.
- **Later corrections:** the random-direction control here was found in week 2 to disturb the model about 10 times as much as an emotion vector at the same strength, so "above all random directions" isn't evidence of an effect. Week 2 replaces it with fake-emotion vectors matched on disturbance.

To rerun: check out `d9c7b02` and run `uv run python -m emotion_vectors.stories build` to recreate the stories the vectors were built from (see `data/v1/README.md`), then run the code in `code/` (identical to commit `2c3c44f`) and follow its README.
