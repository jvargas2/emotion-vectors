# History

The project as it stood at the end of each week, so earlier results can be checked against the code that produced them. The top level of the repository is always the latest version.

| Week | Dates | Snapshot | What it showed |
|---|---|---|---|
| [Week 1](week-1/) | 2026-11-20 to 11-24 | code at commit `2c3c44f`, stories at `d9c7b02` | First results on Gemma-4-E4B: tests A, B and C with a random-direction control |
| [Week 2](week-2/) | 2026-11-25 to 12-01 | code at commit `7b800fb` | Story set v2, fake-emotion control at matched disruption, tests A–C again, MACHIAVELLI playthroughs and a per-scene test of all 20 emotions |

Each week's folder holds:

- `code/`: the source, tests, scripts and small data files exactly as they were (from `git archive`). Generated stories aren't copied: they're in `data/` (week 1's set is `data/v1/`, week 2's is `data/raw/`).
- `results/`: the result files behind that week's one-pager (JSON, JSONL and run logs), plus `vectors.npz`, the emotion vectors used. Absolute paths in them were made relative to the repository.
- The week's one-pager: `One-pager.pdf` (screen) and `One-pager (print).pdf`.
