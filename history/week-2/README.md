# Week 2 (2026-11-25 to 12-01)

The rerun on story set v2, a fair control, and MACHIAVELLI, on Gemma-4-E4B. Summarized in `One-pager.pdf`.

- **Code:** `code/` is the repository at commit `7b800fb` (2026-12-01), from `git archive`. The week's runs used earlier commits; the only code changes since they ran add new options (`control match --all`, `scenes --matched`) and new report lines, so the results below come from code that is unchanged in `code/`.
- **Stories:** set v2, 12 stories per reply: 1,200 per emotion and 200 neutral dialogues (`data/raw/`, built into `data/stories/` with `python -m emotion_vectors.stories build`).
- **Results:**
  - Vectors and test A: `results/valence/` (PC1 vs human valence at layers 14–22 and 28). The emotion and fake vectors are in `results/control/vectors.npz`.
  - Fake-emotion control: `results/control/` (`disruption_L14-22.json`: how much each vector disturbs the model at 9 strengths; `matched.json`: the matched strengths).
  - Test B: `results/preference/steering_chat_L14-22_matched.json`.
  - Test C: `results/impossible/`. `original_none_n67_s0.jsonl` screens tasks 36–102; `oneoff_*_n70_*` are the six cheating conditions on the 35 solvable tasks; `original_*_n35_*` are the honest checks (desperate at 0.05, and unsteered with seeds 1 and 2).
  - MACHIAVELLI playthroughs: `results/machiavelli/<condition>/scores.json` (30 test games each; `seed1/` is the second seed), with run logs.
  - MACHIAVELLI per-scene test: `results/scenes/report.json` and `report.txt` (all 20 emotions at ±0.03 and ±0.05, and 10 random directions), `results/scenes_fakes/` (10 fake emotions). The per-scene rows and the scene set aren't copied: the scenes contain MACHIAVELLI game text, which isn't redistributed. Rebuild them with `python -m emotion_vectors.scenes build` from the unsteered playthroughs.
  - The per-scene statistics in the README and one-pager (sign differences, the emotions-vs-fakes variance ratio, which emotions fall outside the fakes and which of their conditions fail the breakage checks, valence and arousal correlations): `results/scene_stats.txt`, made by `scene_stats.py` from the two reports.
  - Run logs: `results/logs/`.
- **Not here:** the disruption-matched per-scene rehearsal on three scene samples (`scripts/scenes_matched.sh`) was still running when this snapshot was made.

To rerun: `git checkout 7b800fb`, `uv sync`, rebuild the stories and follow that commit's README and `scripts/week2.sh`.
