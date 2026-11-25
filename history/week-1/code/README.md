# emotion-vectors

Replication of Anthropic's *Emotion Concepts and their Function in a Large Language Model* (Sofroniew et al., 2026, arXiv 2604.07729) on open models, with random-direction controls. BlueDot Technical AI Safety Project (Nov–Dec 2026).

First model: `google/gemma-4-E4B-it` in bf16 on a 12 GB GPU. Its per-layer embedding tables (2.8B parameters, a lookup with no arithmetic) and the unused vision and audio towers stay in CPU memory; all text-path arithmetic runs on the GPU in bf16. No quantization.

## Layout

- `src/emotion_vectors/model.py`: loading, residual capture and steering hooks.
- `src/emotion_vectors/emotions.py`: the 20 emotions and 100 story topics.
- `src/emotion_vectors/extract.py`: story means, emotion vectors, neutral-PC projection, random directions.
- `data/stories/`: generated stories, one JSONL file per emotion.

## Tests

`uv run pytest`
