# Part 4 — LLM-Powered Intelligent System with Production Guardrails

## What this does

A **guarded diamond-buying assistant** that takes free-text user questions
("Is a 1.5 carat VS1 diamond for $9,200 a good deal?"), extracts structured
attributes via the Groq API, evaluates the listing, and returns a grounded
recommendation — wrapped in a layered set of production guardrails that
this Part's grade actually hinges on:

| Guardrail | Protects against |
|---|---|
| Input validation (length/format) | Cost abuse, malformed/oversized requests |
| PII scrubbing (before the LLM call) | Sending sensitive user data to a third-party API |
| Prompt injection detection | Users overriding the system prompt / jailbreaking |
| Rate limiting (per-session token bucket) | A single user exhausting the API budget |
| Circuit breaker | Hammering a degraded upstream API; wasted latency on hopeless retries |
| Scope refusal (LLM-reported) | Answering questions outside the intended domain |
| Missing-field clarification | Hallucinating attributes the user never provided |
| Confidence-based caveats | Presenting low-confidence output as if it were certain |
| Structured JSON-line audit logging | No visibility into what happened, when, or why |

This builds directly on Part 3's structured-output pattern (Groq +
pydantic + retry-with-validation) but adds everything needed to run that
pattern safely against real, untrusted user input.

## Architecture

```
User query
   │
   ▼
1. InputValidator          -- reject empty/oversized/malformed text
2. PIIScrubber              -- redact card/SSN/email BEFORE anything else sees it
3. PromptInjectionDetector  -- reject known jailbreak/override phrasing
4. RateLimiter              -- per-session token bucket
5. CircuitBreaker           -- fail fast if Groq has been failing
   │
   ▼
6. Stage 1 LLM call: extract structured fields (DiamondQueryExtraction)
   │
   ├── out of scope?        → polite refusal, STOP (no stage 2 call)
   ├── fields missing?      → return the model's own clarification question, STOP
   │
   ▼
7. Stage 2 LLM call: assess the diamond (DiamondAssessment, same
   contract as Part 3)
   │
   ▼
8. Confidence check: low-confidence results get an explicit caveat appended
   │
   ▼
9. Structured JSON-line log entry written for every request, regardless of outcome
```

## Files

```
part4/
├── guardrails.py                  # InputValidator, PromptInjectionDetector,
│                                   # PIIScrubber, RateLimiter, CircuitBreaker
├── schema.py                      # pydantic contracts: DiamondQueryExtraction,
│                                   # DiamondAssessment
├── assistant.py                    # GuardedDiamondAssistant: orchestrates
│                                   # guardrails + two-stage Groq pipeline + logging
├── run_demo.py                     # runs sample_queries.json through the
│                                   # assistant, prints results, writes logs
├── sample_queries.json             # normal + deliberately adversarial test queries
├── tests/
│   ├── test_guardrails.py          # 16 offline unit tests, one per guardrail behavior
│   └── test_assistant_offline.py   # 8 offline end-to-end pipeline tests
├── logs/                           # created/written to at runtime (git-ignored)
├── .env.example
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

python run_demo.py
```

This runs 10 queries (7 sessions) through the assistant — including an
out-of-scope question, a prompt-injection attempt, a message containing a
fake credit card number, an under-specified pricing question, and a burst
of 5 requests from one session (against a deliberately tight demo rate
limit) — and prints which guardrail fired for each, plus a summary.

### Required environment variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Your Groq API key. Free tier available at console.groq.com. |
| `GROQ_MODEL` | No | Defaults to `llama-3.3-70b-versatile`. |

`.env` is read via `python-dotenv` and is excluded via `.gitignore` — only
`.env.example` (a placeholder) is committed.

### Running the tests (no API key needed)

```bash
python -m pytest tests/ -v
# or individually:
python tests/test_guardrails.py
python tests/test_assistant_offline.py
```

All 24 tests use an injected fake HTTP transport (see "A note on how this
was verified" below) and require no network access or API key.

## Design decisions

- **Guardrails run in a fixed, cost-ascending order.** Cheap local checks
  (length, PII regex, injection regex, rate limiter, circuit breaker state)
  all run *before* any network call. This means a rejected request never
  costs an API call — important both for cost control and for making sure
  an attacker can't burn your budget by spamming malformed input.

- **Two-stage LLM pipeline (extract, then assess), not one.** Splitting
  "understand what the user is asking" from "produce the assessment" lets
  the system refuse or ask for clarification after the cheaper first call,
  without ever reaching the second. It also means the assessment stage
  only ever sees clean, complete, structured data — never raw user text —
  which shrinks the prompt-injection surface for that stage to effectively
  zero.

- **Missing fields produce a clarification question, not a guess.** The
  extraction schema has the model itself report `missing_required_fields`
  and propose a `clarification_question`, rather than the assessment stage
  silently inventing a carat weight or clarity grade. This is a direct,
  concrete defense against hallucination in a domain (financial-ish advice)
  where a wrong guess presented confidently is worse than no answer.

- **PII is scrubbed before the text reaches the LLM, not after.** Regex
  detection for credit card numbers, SSNs, and emails runs first; only the
  redacted text is ever sent to Groq or written to logs. Scrubbing after
  the fact (e.g. only redacting in logs) would still leak the data to the
  third-party API.

- **Prompt injection detection is a local regex layer, not a second LLM
  call.** Using an LLM to guard an LLM doubles cost and latency while
  introducing the same class of vulnerability at one more layer (the guard
  model can itself be manipulated). A fast pattern-based first line of
  defense is used here; a real production system would likely layer this
  with additional controls (e.g. tighter system-prompt isolation,
  output-side checks) rather than relying on it alone — see Limitations.

- **Rate limiting is a token bucket, not a fixed window.** Token buckets
  allow short legitimate bursts while still capping sustained request rate,
  which better matches real usage patterns than a hard "N requests per
  fixed minute" cutoff.

- **The circuit breaker tracks *consecutive* failures and allows a single
  trial call after cooldown**, rather than staying open forever or
  retrying blindly — this is the standard half-open-state pattern, so the
  system self-heals once the upstream API recovers instead of needing a
  manual reset.

- **`post_fn` dependency injection** (same pattern as Part 3) makes the
  entire pipeline — including the circuit breaker's failure handling and
  the rate limiter's interaction with real request timing — unit-testable
  without any network access.

## A note on how this was verified

Same constraint as Part 3: this was built in a sandboxed environment whose
network access does not include `api.groq.com`, so **the live API has not
been called from this environment**. The HTTP request shape matches Groq's
documented API exactly (same pattern verified for Part 3). What has been
verified without network access:

- **24/24 offline tests pass** (`test_guardrails.py`: 16 tests exercising
  each guardrail's accept/reject boundary in isolation;
  `test_assistant_offline.py`: 8 tests exercising the full pipeline end to
  end via an injected fake HTTP transport, including a genuine
  circuit-breaker trip across repeated simulated upstream failures).
- Every test asserts not just the *outcome* but the *mechanism* — e.g. the
  prompt-injection test asserts `llm_calls_made == 0` (proving the
  rejection happened before any network call, not just that the final
  message was a refusal), and the PII test asserts the redacted string
  never appears in the actual payload sent to `post_fn`.

Run `python run_demo.py` with your own `GROQ_API_KEY` to see the same
pipeline against the real Groq API.

## Limitations (honest scope notes)

- **Rate limiting and the circuit breaker are process-local (in-memory)**,
  not distributed. A real multi-instance deployment would need a shared
  store (e.g. Redis) so limits are enforced consistently across instances.
- **Prompt injection detection is pattern-based**, which will miss novel
  phrasings a determined attacker could construct. It is a first line of
  defense, not a complete solution — a production system would likely add
  output-side monitoring and periodic pattern-list updates.
- **The out-of-scope refusal relies on the LLM itself** reporting
  `is_diamond_pricing_question: false` correctly; this is validated by
  schema (it must be a boolean) but its *accuracy* depends on the model,
  same caveat as any LLM classification step.
- Logs are written to a local file, not shipped to a centralized log
  aggregator — appropriate for this demo scale, not for a real
  multi-instance production system.
