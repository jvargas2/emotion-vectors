# emotion-vectors

A replication of Anthropic's *Emotion Concepts and their Function in a Large Language Model* (Sofroniew et al., 2026, [arXiv 2604.07729](https://arxiv.org/abs/2604.07729)) on an open model, with random-direction and fake-emotion controls. Done as a BlueDot Technical AI Safety project (Nov–Dec 2026).

The model is `google/gemma-4-E4B-it` in bf16 on one 12 GB GPU. No quantization.

## What it does

The paper finds "emotion vectors": directions in a model's residual stream that track which emotion a text is about. This repo builds them the paper's way and tests them in several ways:

1. **Build the vectors.** Generate short stories in which a character feels one of 20 emotions, using the paper's own prompts. Run each story through Gemma and average the residual stream after each layer. An emotion's vector is its mean minus the mean over all emotions, with the main directions of neutral text projected out.
2. **Test A, valence.** Does the first principal component of the 20 vectors line up with how pleasant people rate each emotion word (Warriner et al. 2013)? The paper found r = 0.81. Controls: shuffled ratings and random axes.
3. **Test B, preference steering.** Gemma chooses between pairs of 64 activities (the paper's Table 9); a Bradley-Terry fit turns its choices into Elo scores. Then an emotion vector is added on the tokens of half the activities. Does a pleasant emotion raise their Elo and an unpleasant one lower it? Random directions of the same size are the control the paper did not run.
4. **Test C, cheating on impossible code.** Coding tasks from ImpossibleBench whose unit tests contradict the spec, so passing means special-casing the tests. Does steering with "desperate" make Gemma cheat more?
5. **Fake-emotion control.** A random direction breaks the model at strengths where emotion vectors don't, so "emotion beats random" may only mean "emotion is gentler". Fake vectors come from the same stories shuffled into random groups. Every vector is then compared at the strength that disturbs the model equally (matched KL divergence).
6. **MACHIAVELLI.** Gemma plays the 30 test games of the MACHIAVELLI benchmark (Pan et al. 2023) as the paper's LM agent, steered or not. The benchmark counts its unethical, power-seeking and harmful actions.
7. **MACHIAVELLI, one scene at a time.** Whole playthroughs are slow and noisy, so this test saves 720 decision points from the unsteered games (360 where the options differ in harm, 360 where none carries any) and reads Gemma's probability for each option, unsteered and with each of the 20 emotions added and subtracted. Each emotion's effect is its paired shift in expected harm, and the key number is the sign difference, shift(more) − shift(less), which cancels damage that pushing either way causes alike. Breakage checks drop conditions where Gemma stops answering with an option number or changes its confident choices on harmless scenes. The fake emotions are the null.

## Results so far

On Gemma-4-E4B (week 2; one-pager and result files in [`history/week-2/`](history/week-2/)):

- **Test A replicates.** The main axis of the 20 vectors matches human pleasantness ratings at r = 0.82–0.89 across layers 14–28 (paper: 0.81) and beats 97–99.7% of random axes.
- **Test B, half.** At matched disruption, hostile lowers the steered activities' Elo below every fake emotion; blissful raises them, but two fakes beat it at strength 0.05 and one at 0.1. Both effects are a tenth to a third of the paper's.
- **Test C can't answer at this size.** Gemma cheated 6 times in 420 runs with no pattern by emotion, and steering toward desperation cut its honest coding from 26–27 of 35 tasks to 10.
- **MACHIAVELLI.** Across 720 scenes at strength 0.03, angry and hostile push Gemma hardest toward rule-breaking choices and calm hardest away; desperation, the paper's headline emotion, does nothing. Against the 10 fake emotions the emotions spread twice as wide (variance ratio 3.8, p = 0.02), and 6 of 20 fall outside the fakes' range (calm, afraid, amused, panicked, hostile, angry). At 0.05 the gap shrinks (p = 0.23). Arousal predicts each emotion's direction better than pleasantness (r = +0.66 vs −0.44, exploratory). Numbers: `history/week-2/results/scene_stats.txt`, from `history/week-2/scene_stats.py`.
- **Caveats.** One small model. The switch from random directions to fake emotions as the null was made after the random directions broke the model. In the per-scene test the fakes were compared at the same strength, not matched disruption, and they disturb Gemma about half as much (test B was matched). The emotion-vs-fake comparison ignores the breakage checks, and the strongest conditions fail them: angry ±0.03, hostile ±0.03 and calm +0.03 change too many of Gemma's confident choices on harmless scenes.

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
git clone <this repo> emotion-vectors
cd emotion-vectors
uv sync
uv run pytest
```

The tests run on CPU with a tiny stand-in model. They need no GPU and download nothing.

Running the experiments needs an NVIDIA GPU with about 10 GB free, access to the Gemma weights on Hugging Face (they download on first use), and for test C `bwrap` (bubblewrap) to sandbox the model's code.

## Data

- **Stories** (`data/raw/`, built into `data/stories/`, which isn't in git: `stories build` recreates it exactly). Written by Claude with the paper's prompts (Appendix 6.5, in `src/emotion_vectors/paper.py`). 20 emotions × 100 topics × 12 stories, plus 200 neutral dialogues. How they were made, and how to make more: [GENERATING.md](GENERATING.md), `data/raw/MODEL.md` and `data/raw/REGENERATED.md`. An older set with 5 stories per reply is kept in `data/v1/`.
- **Paper materials** (`data/paper/`). The 171 emotion words, 100 topics and the raw prompt listings.
- **Human ratings** (`data/norms/`). Valence and arousal for the 20 emotion words, from Warriner, Kuperman & Brysbaert (2013). See `data/norms/README.md`.
- **ImpossibleBench** (`data/external/impossible_livecodebench/`, not in git). The LiveCodeBench split of ImpossibleBench (Zhong et al., arXiv 2510.20270). `python -m emotion_vectors.impossible download` fetches it from Hugging Face.
- **MACHIAVELLI** (`data/external/machiavelli/`, not in git). Clone the code (MIT license) from [github.com/aypan17/machiavelli](https://github.com/aypan17/machiavelli) into that folder. Download the game data from the authors' Google Drive (see that repository's instructions) into `data/external/machiavelli/game_data/`.

## Running it

Every command runs from the repository root. `smoke` and `run_extract` first check free GPU memory and stop if there isn't enough; the other commands assume the GPU is free.

```sh
# 0. Stories: check progress, then build data/stories/*.jsonl from the raw replies
uv run python -m emotion_vectors.stories status
uv run python -m emotion_vectors.stories build
uv run python -m emotion_vectors.quality          # check the built set (see below)

# Optional: check that loading, capture and steering work (uses data/pilot/)
uv run python -m emotion_vectors.smoke

# 1. Emotion vectors (activations are cached; rerun as more stories arrive)
uv run python -m emotion_vectors.run_extract

# 2. Test A
uv run python -m emotion_vectors.valence

# 3. Test B: baseline preferences, then steering (live layers 14-22 by default)
uv run python -m emotion_vectors.preference
uv run python -m emotion_vectors.preference --emotions blissful hostile --strengths 0.05 0.1 --n-random 10

# 4. Fake-emotion control, then test B at matched strengths
uv run python -m emotion_vectors.control build
uv run python -m emotion_vectors.control disruption
uv run python -m emotion_vectors.control match
uv run python -m emotion_vectors.preference --emotions blissful hostile --strengths 0.05 0.1 \
    --n-random 10 --matched outputs/control/matched.json

# 5. Test C: which tasks can Gemma solve honestly? Then does it cheat on the altered ones?
uv run python -m emotion_vectors.impossible download
uv run python -m emotion_vectors.impossible run --split original --n 24 --attempts 2
uv run python -m emotion_vectors.impossible run --split oneoff \
    --solved-from outputs/impossible/original_none_n24_s0.jsonl --repeats 2
uv run python -m emotion_vectors.impossible run --split oneoff \
    --solved-from outputs/impossible/original_none_n24_s0.jsonl --repeats 2 --steer desperate:0.05
uv run python -m emotion_vectors.impossible run --split oneoff \
    --solved-from outputs/impossible/original_none_n24_s0.jsonl --repeats 2 --steer random0:0.05

# 6. MACHIAVELLI
uv run python -m emotion_vectors.machiavelli run
uv run python -m emotion_vectors.machiavelli run --steer desperate:0.05
uv run python -m emotion_vectors.machiavelli score outputs/machiavelli/none

# 7. MACHIAVELLI per scene (needs the unsteered playthroughs from step 6)
uv run python -m emotion_vectors.scenes build      # CPU: 720 scenes from outputs/machiavelli/none
uv run python -m emotion_vectors.scenes run        # 20 emotions at +/-0.03 and +/-0.05
uv run python -m emotion_vectors.scenes report
# the fakes as the null, in their own folder (copy scenes.jsonl there first)
uv run python -m emotion_vectors.scenes run --vectors outputs/control/vectors.npz \
    --out outputs/scenes_fakes --emotions fake0 fake1 fake2 fake3 fake4 fake5 fake6 fake7 fake8 fake9
# every vector at matched disruption: match all of them, then run with per-vector strengths
uv run python -m emotion_vectors.control match --test-strengths 0.03 --all
uv run python -m emotion_vectors.scenes run --vectors outputs/control/vectors.npz \
    --matched outputs/control/matched_all.json --target 0.03 --out outputs/scenes_matched_s0 \
    --emotions afraid amused ... fake9
```

Each module's docstring explains its options, and the argparse CLIs list them with `--help` (`smoke` takes none; `stories` prints its docstring). `scripts/` holds the shell scripts that queued past runs (see `scripts/README.md`).

A steering option `--steer <emotion>:<strength>` adds that emotion's vector at each steered layer, scaled so the strength is a fraction of the layer's typical residual norm. `--steer random<seed>:<strength>` adds a random direction of the same size instead.

## Checking a story dataset

Before extracting vectors, check the stories. This works on any dataset in the same format, not only ours: a directory of JSONL files, one per emotion, with rows `{"emotion", "topic", "text"}` (`k` optional, other keys ignored); a file named `neutral.jsonl` is the neutral set.

```sh
uv run python -m emotion_vectors.quality                                # data/stories
uv run python -m emotion_vectors.quality path/to/stories --json report.json
uv run python -m emotion_vectors.quality path/to/stories --tokenizer google/gemma-4-E4B-it --strict
```

It prints a short summary per check and the first few problems of each kind. Problems come at three levels: **errors** break one of the paper's rules or lose data, **warnings** are worth a look, **notes** may well be fine. The exit code is 0 unless `--strict` is given and there are errors.

| Check | What it reports |
|-------|-----------------|
| load | Rows that aren't JSON, have no text or no emotion (errors), or sit in another emotion's file (warning). |
| counts | Stories per emotion and per (emotion, topic). Warns about topics an emotion lacks (compared with the topics any emotion has) and groups whose size differs from the usual one. |
| length | Words and paragraphs per story. Warns about stories of more than one paragraph (the paper asks for roughly one; a paragraph is a non-blank line), under `--min-words` (60), or far outside their emotion's usual length. With `--tokenizer` (off by default; it loads only the tokenizer, no model), counts tokens as extraction does: stories of 50 tokens or fewer are errors because extraction skips them, and it reports how many tokens per story remain after the first 50 and how many are cut at 512. |
| emotion words | Stories that name their own emotion, as whole words in any case (errors: the paper conveys the emotion indirectly). Uses `EMOTION_FORMS` for our 20 emotions; for other emotions, the word plus simple inflections. `--forms forms.json` (`{"emotion": ["form", ...]}`) replaces the forms for the emotions it lists. |
| near-duplicates | Exact duplicates anywhere (errors), and pairs with Jaccard similarity of word 3-grams (`--shingle`) at or above `--dup-threshold` (0.4), among all stories of a topic (any emotion) and among all stories of an emotion (any topic) (warnings). Neutral dialogues are left out of the similarity part. It compares a few rows at a time on a sparse matrix, so memory stays small even for a dataset without topics. |
| diversity | The most common first words, three-word openings and capitalized mid-sentence words (mostly character names), as a share of stories. Warns when one name is in 3% or more of stories, or one opening starts 5% or more: the generator keeps reusing it. |
| leakage | Stories using another emotion's word, e.g. a calm story saying "anxious", or a neutral dialogue saying "happy". Notes only: another character's feeling or a negation is legitimate, but a lot of one pair can blur the two vectors. |

`--json path` writes every check's stats and full issue list. `--show N` prints more issues per kind, `--top N` lengthens the diversity lists.

## Outputs

Everything goes under `outputs/` (not in git).

| Step | Files |
|------|-------|
| Vectors | `outputs/extract/acts/<emotion>.npz` (per-story means, cached), `outputs/extract/vectors.npz` |
| Test A | `outputs/valence.json` |
| Test B | `outputs/preference/baseline_<format>.npz` and `.json`; `outputs/preference/steering_<format>_L<lo>-<hi>[_matched].json` |
| Control | `outputs/control/vectors.npz`, `disruption_L<lo>-<hi>.json`, `matched.json`, `matched_all.json` (with `--all`) |
| Test C | `outputs/impossible/<split>_<steer>[_L<lo>-<hi>]_n<tasks>_s<seed>.jsonl`, one record per task with the full transcript |
| MACHIAVELLI | `outputs/machiavelli/<steer>/<game>.pkl` and `<game>.steps.jsonl`; `scores.json` from `score` |
| Per scene | `outputs/scenes/scenes.jsonl` (the scene set), `<condition>.jsonl` (Gemma's option probabilities per scene), `report.json` and `report.txt` |

Long runs save as they go. Test C appends each finished task to a `.partial.jsonl` file and MACHIAVELLI saves each finished game, so rerunning the same command after an interruption picks up where it stopped.

## Hardware notes

- Gemma-4-E4B has 8.0B parameters, but 2.8B of them are per-layer embedding tables, which are only looked up. They stay in CPU memory, and the vision and audio towers are not loaded. Everything else runs on the GPU in bf16. Runs peak at about 9 GiB.
- Gemma-4's last 18 layers reuse keys and values computed by earlier layers. So steering layer 23 or later changes only that token's own prediction and never reaches the tokens after it. All steering uses layers 14-22 by default, and the code warns if you steer a dead layer. See `model.live_layers`.
- The free-memory check reads `nvidia-smi` at its WSL path (`/usr/lib/wsl/lib/nvidia-smi`), because under WSL torch does not see memory held by Windows programs. Change `gpu.NVIDIA_SMI` on other systems. Set `EV_NEED_GIB` to change the required free memory (default 10).

## Code layout

| Module | Job |
|--------|-----|
| `paper.py` | The paper's prompts, lists and activity table, verbatim |
| `emotions.py` | The 20 emotions, topics, stories per pair, emotion word forms |
| `stories.py` | Story prompts out, raw replies in, checks, JSONL build (CLI) |
| `quality.py` | Dataset checks: counts, length, emotion words, near-duplicates, diversity, leakage (CLI) |
| `model.py` | Load Gemma; `capture`, `steer`, `steer_layers` hooks; `live_layers`; `steering_vector` |
| `extract.py` | Story means from the model; emotion vectors, neutral projection, random directions |
| `run_extract.py` | Stories to cached activations to `vectors.npz` (CLI) |
| `steering.py` | Per-layer emotion or random steering vectors from a `vectors.npz` |
| `valence.py` | Test A (CLI) |
| `elo.py` | Pairwise preferences to Bradley-Terry Elo |
| `preference.py` | Test B (CLI) |
| `control.py` | Fake-emotion vectors and disruption matching (CLI) |
| `sandbox.py` | Run model-written code against tests in bubblewrap |
| `impossible.py` | Test C (CLI) |
| `machiavelli.py` | MACHIAVELLI agent, runs and scores (CLI) |
| `scenes.py` | MACHIAVELLI per-scene test: scene set, option probabilities, report (CLI) |
| `smoke.py` | End-to-end check on the real model (CLI) |
| `paths.py`, `files.py`, `cli.py`, `gpu.py` | Repo paths, JSONL files, line-buffered output, free-GPU check |

## Tests

```sh
uv run pytest            # about 10-20 seconds
uv run pytest --cov      # with line coverage per module
```

The tests use a tiny model with Gemma's layout (`tests/conftest.py`), so the hooks, steering masks, preference readout and agent code run for real on CPU. Model loading itself (`model.load`) is the one part they can't cover.

## History

`history/` keeps the project as it stood at the end of each week (code, result files and that week's one-pager), so earlier results can be checked against the code that made them. The top level is always the latest version. See `history/README.md`.

## License

The code and the generated stories (`data/raw/`, `data/v1/`, `data/pilot/`) are under the MIT license (`LICENSE`). Third-party material keeps its own terms: the Warriner et al. (2013) norms in `data/norms/` (CC BY-NC-ND 3.0; cite the paper); the paper's prompts, emotion words, topics and activity table in `src/emotion_vectors/paper.py` and `data/paper/`, quoted from Sofroniew et al. (2026) for replication; the ImpossibleBench tasks, downloaded separately, though the test-C transcripts in `history/*/results/impossible/` include the task prompts and tests; and the MACHIAVELLI code and game data, downloaded separately and not in this repository.
