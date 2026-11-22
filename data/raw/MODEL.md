# Generator

Claude Opus 5.5 (`claude-opus-5-5`) via Claude Code on Jorge's subscription, from 2026-11-22.

Each prompt (from `uv run python -m emotion_vectors.stories prompt ...`) is sent as a fresh, bare headless call, with the reply saved verbatim:

```
claude -p --model claude-opus-5-5 --system-prompt "" --tools "" --setting-sources "" \
  --strict-mcp-config --disable-slash-commands --no-session-persistence --output-format json
```

No tools, no CLAUDE.md, no memory, no shared context between calls. Claude Code still attaches a short block of workspace/account metadata (about 900 input tokens in total per call). Extended thinking is on by default (a few hundred thinking tokens per reply).
