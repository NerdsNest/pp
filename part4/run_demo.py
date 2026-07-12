"""
Part 4: LLM-Powered Intelligent System with Production Guardrails
Runs a batch of queries -- both normal and deliberately adversarial --
through GuardedDiamondAssistant and prints/logs the outcome of each.

Run:
    export GROQ_API_KEY=your_key_here     # or use a .env file
    python run_demo.py

Produces:
    - Console output: one line per query showing which guardrail (if any)
      fired and the final outcome
    - logs/requests.log: structured JSON-line audit log of every request
    - A final summary of guardrail trigger counts and total LLM calls made
"""

import os
import sys
import json
from collections import Counter
from dotenv import load_dotenv

from assistant import GuardedDiamondAssistant

load_dotenv()


def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERROR: GROQ_API_KEY is not set. Copy .env.example to .env and add your key,")
        print("or export GROQ_API_KEY=your_key_here before running this script.")
        sys.exit(1)

    model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

    # Deliberately tight rate limit (capacity=3, negligible refill) so the
    # demo's repeated queries from "user_alice" visibly trip the limiter --
    # in a real deployment these would be tuned to your actual traffic/cost budget.
    assistant = GuardedDiamondAssistant(
        api_key=api_key, model=model,
        rate_limit_capacity=3, rate_limit_refill_per_sec=1 / 3600,
    )

    with open("sample_queries.json") as f:
        queries = json.load(f)

    guardrail_counts = Counter()
    outcome_counts = Counter()

    for i, q in enumerate(queries, 1):
        session_id, text = q["session_id"], q["text"]
        print(f"\n[{i}/{len(queries)}] session={session_id!r} query={text[:70]!r}...")
        result = assistant.handle_query(session_id, text)

        outcome_counts[result.outcome] += 1
        if result.guardrail_triggered:
            guardrail_counts[result.guardrail_triggered] += 1

        print(f"  outcome: {result.outcome}"
              + (f" (guardrail: {result.guardrail_triggered})" if result.guardrail_triggered else ""))
        print(f"  message: {result.message}")
        print(f"  latency: {result.latency_ms:.0f}ms, llm_calls: {result.llm_calls_made}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total queries:        {len(queries)}")
    print(f"Total LLM calls made: {assistant.total_llm_calls}")
    print(f"Outcomes:             {dict(outcome_counts)}")
    print(f"Guardrails triggered: {dict(guardrail_counts)}")
    print(f"\nFull audit log written to logs/requests.log")


if __name__ == "__main__":
    main()
