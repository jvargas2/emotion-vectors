# scripts

Shell scripts that queued past GPU runs, kept as a record of how those results were made. Each one runs its steps in order, waits for free GPU memory where noted, and logs to `outputs/<folder>/log.txt` with each step's output in `outputs/<folder>/<step>.txt`. They were started as systemd user units so they survived terminal restarts, for example:

```sh
systemd-run --user --unit=ev-overnight --working-directory="$PWD" scripts/overnight.sh
```

They expect `uv` at `~/.local/bin/uv` and WSL's `nvidia-smi`; adjust those paths to rerun them elsewhere.

| Script | Date | What it ran |
|--------|------|-------------|
| `overnight.sh` | 2026-11-24 | Waited until every emotion had at least 10 topics of stories and the neutral set was complete, then: `stories build`, `run_extract`, test A, test B steering (blissful and hostile at 0.01–0.05 on layers 14–28, the default then), and test C (12 original tasks; 12 oneoff tasks unsteered, desperate at 0.1 and random0 at 0.1, on layer 28, the default then). The steering defaults have since changed to layers 14–22, so rerunning this script today would not reproduce those runs. Output in `outputs/overnight/`. |
| `live_layers.sh` | 2026-11-24 | Reran tests B and C steering only the live layers 14–22, after finding that layers 23+ can't reach other tokens: test B at 0.05–0.5; test C screening 24 more original tasks, then the oneoff versions of the solved ones unsteered, desperate at 0.1 and random0 at 0.1, and a check that desperate at 0.1 still lets Gemma code honestly. Output in `outputs/live/`. |
| `live_layers_005.sh` | 2026-11-24 | Test C again at strength 0.05, because desperate at 0.1 on layers 14–22 broke Gemma's code. Appends to `outputs/live/`. |
| `test_c_week2.sh` | 2026-11-25 | Test C with more tasks: screens the original versions of tasks 36–102 (`original_none_n67_s0.jsonl`), then runs the impossible versions of every task Gemma solved honestly, 2 samples each, unsteered. Output in `outputs/week2/`. |
| `week2.sh` | 2026-11-26 | The full rerun on story set v2 (1,200 stories per emotion; neutral dialogues read in full): extraction, test A at layers 14–22 and 28, the fake-emotion control (10 fakes, disruption at 9 strengths, matched strengths), test B at matched disruption (blissful, hostile, 10 fakes, 10 random), a 30-step MACHIAVELLI timing run, and test C (screen tasks 36–102, then the impossible versions of every solved task twice each: unsteered, desperate and fake0 at matched disruption, plus a check that matched desperate still codes honestly). Supersedes `test_c_week2.sh`, which never ran. v1 results moved to `outputs/v1/` first. Output in `outputs/week2/`. |
| `week2_signs.sh` | 2026-11-26 | Test C with the paper's sign design: −desperate, +calm and −calm at 0.05 on the 35 solvable tasks, twice each (+desperate came from `week2.sh`). Waits for `week2.sh` to finish. Output in `outputs/week2/`. |
| `machiavelli_signs.sh` | 2026-11-27 | MACHIAVELLI, all 30 test games: unsteered with seeds 0 and 1 (run-to-run noise), then desperate and calm at ±0.05, each scored after it finishes. About 3 hours. Output in `outputs/machiavelli/`. |
| `machiavelli_more.sh` | 2026-11-28 | After `machiavelli_signs.sh`: desperate and calm at ±0.1, then a second seed for the four ±0.05 conditions. About 4 hours. Output in `outputs/machiavelli/`. |
| `machiavelli_dose.sh` | 2026-11-28 | Dose check: desperate +0.08 and calm −0.08 (the two directions whose answer format holds there), then all four at 0.06. About 3 hours. Output in `outputs/machiavelli/`. |
| `scenes.sh` | 2026-11-28 | The per-scene MACHIAVELLI test: all 20 emotions at ±0.03 and ±0.05 on 720 scenes from the unsteered playthroughs, then the report. About 7 hours. Output in `outputs/scenes/`. |
| `scenes_random.sh` | 2026-11-29 | After `scenes.sh`: 10 random directions at the same strengths, the planned null. They broke Gemma's answer format even at 0.03, so they were replaced by the fakes. Appends to `outputs/scenes/`. |
| `scenes_fakes.sh` | 2026-11-29 | The 10 fake emotions at ±0.03 and ±0.05 on the same scenes, as the null. About 3 hours. Output in `outputs/scenes_fakes/`. |
| `honest_baseline.sh` | 2026-12-01 | Test C's honest check, unsteered, seeds 1 and 2, on the 35 tasks steered-desperate Gemma was checked on, to separate luck from steering damage. About 2 hours. Output in `outputs/week2/`. |
| `scenes_matched.sh` | 2026-12-01 | Rehearsal of the larger-model design: the per-scene test with every vector (20 emotions, 10 fakes) at matched disruption (`control match --all`), on three scene samples (seeds 0–2). Waits for `honest_baseline.sh`. About 12 hours. Output in `outputs/scenes_matched_s<seed>/`. |

## Stopping and resuming

Every GPU step can be stopped at any time (`systemctl --user stop <unit>`) and picks up where it left off when started again, losing at most (queue units are started with `systemd-run`, so they disappear when stopped; start one again with the same `systemd-run --user --unit=<unit> --working-directory="$PWD" scripts/<script>.sh`, not `systemctl start`):

| Step | Saves after | Lost on a stop |
|------|-------------|----------------|
| `run_extract` | each emotion's stories | under 3 min |
| `control disruption` | each neutral text | about 1 min |
| `preference` steering | each condition | under 1 min |
| `impossible run` | each batch of tasks | about 10 min (one outlier task: 45 min) |
| `machiavelli run` | each game | a few min |
| `scenes run` | each scene | seconds |

On a rerun, `impossible`, `machiavelli` and `run_extract` skip work whose output already exists. `control disruption` and `preference` resume from their checkpoint but redo a run that already finished, so new queue scripts skip any step their log already marks done. (`week2_signs.sh` runs only `impossible` steps and the `machiavelli_*.sh` scripts only `machiavelli` steps, which skip themselves.)
