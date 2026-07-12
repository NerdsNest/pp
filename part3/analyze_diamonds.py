"""
Part 3: LLM Integration with Structured Outputs
Calls the Groq API (OpenAI-compatible /chat/completions endpoint) to turn a
diamond's raw attributes into a structured, schema-validated buyer assessment.

Run:
    export GROQ_API_KEY=your_key_here      # or put it in a .env file
    python analyze_diamonds.py

Produces:
    - Console output: one structured assessment per sample diamond
    - outputs/assessments.json   (all validated results, machine-readable)

Environment variables (see .env.example):
    GROQ_API_KEY   required. Get one free at https://console.groq.com
    GROQ_MODEL     optional. Defaults to "llama-3.3-70b-versatile"
"""

import os
import sys
import json
import time
import requests
from pydantic import ValidationError
from dotenv import load_dotenv

from schema import DiamondAssessment, build_groq_json_schema

load_dotenv()  # reads .env into os.environ if present; never commit that file

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are an expert diamond grading and pricing assistant.
Given a diamond's attributes (carat, cut, color, clarity, dimensions, and its
current listed price in USD), assess whether the listed price is a good deal.

Ground your reasoning in standard diamond valuation logic:
- Price scales roughly with the cube of carat weight, but jumps sharply at
  "psychological" carat thresholds (0.5, 1.0, 1.5, 2.0 ct).
- Cut, color, and clarity all affect price, but carat and physical size
  dominate.
- Flag any diamond whose dimensions (x, y, z) look inconsistent with its
  carat weight, or whose depth/table percentages fall outside typical
  "ideal proportions" ranges (depth 59-62.5%, table 54-61%), as a risk.

Respond only with a JSON object matching the required schema. Do not include
any text outside the JSON object."""


def call_groq_structured(diamond: dict, api_key: str, model: str = DEFAULT_MODEL,
                          max_retries: int = 3, post_fn=requests.post) -> DiamondAssessment:
    """
    Calls Groq's chat completions endpoint requesting a JSON-schema-shaped
    response, then validates it against our pydantic model.

    Retries on three distinct failure modes, each of which is realistic in
    production LLM integrations:
      - transient network/HTTP errors (requests.RequestException)
      - the model returning text that isn't valid JSON (json.JSONDecodeError)
      - the model returning valid JSON that doesn't satisfy our schema,
        e.g. a value outside an enum or a missing field (ValidationError)

    `post_fn` is injectable so this function can be unit-tested offline
    without hitting the real network (see tests/test_offline.py).
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(diamond)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "diamond_assessment",
                "strict": False,
                "schema": build_groq_json_schema(),
            },
        },
    }

    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = post_fn(GROQ_URL, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            data = json.loads(content)
            return DiamondAssessment.model_validate(data)

        except requests.RequestException as e:
            last_error = f"network/HTTP error: {e}"
        except json.JSONDecodeError as e:
            last_error = f"model did not return valid JSON: {e}"
        except (ValidationError, KeyError, IndexError) as e:
            last_error = f"response failed schema validation: {e}"

        wait = 2 ** attempt
        print(f"  [attempt {attempt}/{max_retries}] failed ({last_error}); "
              f"retrying in {wait}s..." if attempt < max_retries else
              f"  [attempt {attempt}/{max_retries}] failed ({last_error}); giving up.")
        if attempt < max_retries:
            time.sleep(wait)

    raise RuntimeError(f"Groq call failed after {max_retries} attempts: {last_error}")


def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERROR: GROQ_API_KEY is not set. Copy .env.example to .env and add your key,")
        print("or export GROQ_API_KEY=your_key_here before running this script.")
        sys.exit(1)

    model = os.environ.get("GROQ_MODEL", DEFAULT_MODEL)

    with open("sample_diamonds.json") as f:
        diamonds = json.load(f)

    results = []
    for i, diamond in enumerate(diamonds, 1):
        print(f"\n[{i}/{len(diamonds)}] Assessing diamond: {diamond}")
        try:
            assessment = call_groq_structured(diamond, api_key=api_key, model=model)
            print(f"  -> {assessment.value_assessment} "
                  f"(confidence {assessment.confidence_score:.2f}), "
                  f"recommended action: {assessment.recommended_action}")
            print(f"  -> {assessment.summary}")
            results.append({"input": diamond, "assessment": assessment.model_dump()})
        except RuntimeError as e:
            print(f"  -> FAILED: {e}")
            results.append({"input": diamond, "assessment": None, "error": str(e)})

    os.makedirs("outputs", exist_ok=True)
    out_path = "outputs/assessments.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} results to {out_path}")


if __name__ == "__main__":
    main()
