# Generator (story set v2)

Claude Opus 5.5 (`claude-opus-5-5`) via Claude Code on Jorge's subscription, from 2026-11-25. (The paper used Claude Sonnet 4.5; Opus 5.5 is Jorge's choice and a known difference.) The earlier set, v1 (5 stories per reply), is in `data/v1/`.

Each (emotion, topic) is one fresh, bare headless call; the reply is saved verbatim to `stories/<emotion>/<topic>.txt`:

```
claude -p --model claude-opus-5-5 --system-prompt "<story template>" --tools "" \
  --setting-sources "" --strict-mcp-config --disable-slash-commands \
  --no-session-persistence --output-format json
```

- **System prompt:** the paper's story template (§6.5 says it was the system prompt), from `emotion_vectors.stories.story_prompt(emotion, topic, n=12)`, so `n_stories = 12` (§1.1: "12 stories per topic per emotion"; the paper doesn't say how many per request).
- **User message:** `Write the stories. Each story should be short, roughly one paragraph.` The paper doesn't give its user turn; the length wording quotes §1.1 ("short (roughly one paragraph) stories"). Without it, Opus wrote ~290-word multi-paragraph stories; with it, 98–173 words, one paragraph (pilot of 5, 2026-11-25).
- **Sampling:** default temperature (the paper states none). Extended thinking on by default.
- No tools, no CLAUDE.md, no memory, no shared context between calls. Claude Code still attaches a short block of workspace/account metadata (~900 input tokens per call).
- Run in parallel (4 workers); calls are independent, so order and concurrency don't affect replies.

Neutral dialogues (`neutral/`) are unchanged from v1: paper neutral prompt as the user message, 2 dialogues per topic.
