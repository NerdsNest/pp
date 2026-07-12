# Part 3 — LLM Integration with Structured Outputs

## What this does

Calls the **Groq API** (OpenAI-compatible `/chat/completions` endpoint,
`https://api.groq.com/openai/v1/chat/completions`) to turn a diamond's raw
attributes (carat, cut, color, clarity, dimensions, listed price) into a
structured, machine-readable buyer assessment — a JSON object with a
verdict (`undervalued` / `fairly_priced` / `overvalued`), a confidence
score, an estimated fair price, a plain-English summary, value drivers,
risk flags, and a recommended action (`buy` / `negotiate` / `pass`).

This demonstrates the full structured-output loop: define a schema →
request JSON-shaped output from the LLM → validate every response against
that schema on the client side → retry on failure rather than silently
accepting bad data.

## Files

```
part3/
├── schema.py               # pydantic model = the output contract; also
│                            # generates the JSON Schema sent to Groq
├── analyze_diamonds.py      # main script: calls Groq, validates, retries, saves
├── sample_diamonds.json     # 6 diverse sample diamonds to run through the pipeline
├── tests/
│   └── test_offline.py      # offline tests of the retry/validation logic
│                            # (no network or API key required)
├── outputs/                  # created by analyze_diamonds.py on first run
│                              # (holds assessments.json; not pre-committed, see note below)
├── .env.example              # documents required env var names
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and paste in a free API key from https://console.groq.com

python analyze_diamonds.py
```

### Required environment variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Your Groq API key. Free tier available at console.groq.com. |
| `GROQ_MODEL` | No | Defaults to `llama-3.3-70b-versatile`. |

The key is read from a local `.env` file via `python-dotenv` (or from an
already-exported shell variable). **`.env` is excluded via `.gitignore`
and is never committed** — only `.env.example` (with a placeholder) is in
the repo.

### Running the offline tests

No API key or network access needed for these — they inject a fake HTTP
transport to test the retry/validation logic in isolation:

```bash
python -m pytest tests/test_offline.py -v
# or: python tests/test_offline.py
```

## Design decisions

- **`response_format: json_schema`, not just `json_object` mode.** Groq
  supports both a loose "JSON mode" (any valid JSON) and a schema-guided
  mode. We use the schema-guided mode so the model is steered toward the
  right field names and types up front — but see the next point for why we
  don't stop there.

- **Client-side validation is mandatory, not optional.** Groq's docs are
  explicit that only two models (`openai/gpt-oss-20b`/`120b`) support truly
  strict, constrained-decoding schema enforcement; for most models
  (including the one used here) schema adherence is best-effort. So every
  response is re-validated with `pydantic` regardless of what
  `response_format` was requested — the API's schema guidance reduces how
  often we need to retry, it doesn't remove the need to check.

- **Three distinct retryable failure modes are handled separately**:
  network/HTTP errors, responses that aren't valid JSON at all, and
  responses that are valid JSON but fail our schema (wrong enum value,
  out-of-range confidence score, missing field). Each is caught, logged
  with which attempt failed and why, and retried with exponential backoff
  (2s, 4s, 8s...) up to `max_retries` (default 3) before raising instead of
  ever returning unvalidated data to the caller.

- **`post_fn` dependency injection.** `call_groq_structured()` takes the
  HTTP-call function as a parameter (defaulting to `requests.post`). This
  is what makes `tests/test_offline.py` possible — tests substitute a fake
  transport that returns canned (good or deliberately broken) responses,
  so the retry/validation logic can be verified deterministically without
  hitting the real network or spending API credits.

- **Pydantic `Literal` types for enums** (`value_assessment`,
  `recommended_action`) rather than free-text strings, so downstream code
  can safely branch on the value without fuzzy string matching.

## Example output shape

Running `analyze_diamonds.py` against `sample_diamonds.json` writes
`outputs/assessments.json` with entries shaped like this (illustrative —
the LLM's actual numbers and wording will vary per run):

```json
{
  "input": {
    "carat": 2.29, "cut": "Premium", "color": "I", "clarity": "VS2",
    "depth": 60.8, "table": 60.0, "price": 18823, "x": 8.5, "y": 8.47, "z": 5.16
  },
  "assessment": {
    "value_assessment": "fairly_priced",
    "confidence_score": 0.78,
    "estimated_fair_price_usd": 18500.0,
    "summary": "A large 2.29ct diamond with strong VS2 clarity and premium cut; price is consistent with its size and quality tier.",
    "key_value_drivers": ["carat", "cut", "clarity"],
    "risk_flags": [],
    "recommended_action": "buy"
  }
}
```

## A note on how this was verified

This code was developed and tested in a sandboxed environment whose network
access is restricted to a small allowlist of domains (package registries,
GitHub, etc.) that does **not** include `api.groq.com`. So while the HTTP
request/response handling follows Groq's documented API shape exactly
(verified against their current docs), **the live API call itself has not
been executed against the real Groq endpoint** — that will happen the first
time you run `analyze_diamonds.py` with your own `GROQ_API_KEY`.

What *has* been verified end-to-end, without needing network access:
- `tests/test_offline.py` (5/5 passing) exercises the exact same
  `call_groq_structured()` function the real script uses, via an injected
  fake HTTP transport — covering the happy path, invalid-JSON retry,
  schema-violation retry, and give-up-after-max-retries behavior.
- `schema.py`'s JSON Schema output was inspected directly and confirmed to
  match Groq's structured-outputs requirements (`additionalProperties:
  false`, all properties listed under `required`).

`outputs/assessments.json` is **not** included as a pre-generated file for
this reason — running `python analyze_diamonds.py` with a real key will
create it from a genuine Groq response. If your grading process also can't
reach the public internet, the offline tests are the fallback evidence that
the integration logic itself is correct.
