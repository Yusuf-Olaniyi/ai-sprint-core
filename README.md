# ai-sprint-core

Shared base for my AI engineering portfolio projects: an LLM intent classifier with retries, output validation and tests, plus scripts for calling Groq.

## Setup

```bash
uv sync
cp .env.example .env   # then add your GROQ_API_KEY
```

## Run the tests

```bash
uv run pytest -v
```

The tests mock the LLM, so they run in under a second and never call the API.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/groq_smoke.py` | One real Groq call; prints the reply, token usage and latency |
| `scripts/list_models.py` | Lists the model IDs available to your API key |

## Design decisions

- **The LLM function is injected** into `IntentClassifier`, so tests can simulate timeouts and malformed output deterministically.
- **Only timeouts are retried**, with exponential backoff and full jitter. Invalid output is a permanent error and fails immediately.
- **All LLM output is validated** (JSON object, allowed intent, non-boolean confidence between 0 and 1) before it is returned.
- **Failed results are not cached**, because a bad response may be a one-off.
- **Default model: `qwen/qwen3.8-27b`.** In a one-call smoke test it used about 3.5 times fewer tokens than `openai/gpt-oss-20b` (62 vs 219 total). Chosen on token cost; to be re-evaluated against a task evaluation set.

## Known limitations

- The retry logic catches Python's `TimeoutError`, but the Groq SDK raises its own exception types. A provider wrapper that maps them is next.
- The cache is an unbounded in-memory dictionary, lost on restart.
- The model comparison is based on a single call, not a proper evaluation.