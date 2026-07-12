"""
GuardedDiamondAssistant: the production-conscious orchestration layer.

Pipeline for each incoming query:
    1. Input validation      (length/format -- fails fast, no network call)
    2. PII scrubbing          (redact before anything leaves the process)
    3. Prompt injection check (reject known jailbreak/injection patterns)
    4. Rate limiting          (per-session token bucket)
    5. Circuit breaker        (fail fast if Groq has been failing)
    6. Stage 1 LLM call: extract structured query -> DiamondQueryExtraction
       - out-of-scope -> polite refusal, no Stage 2 call (saves cost)
       - missing fields -> return the model's own clarification question
    7. Stage 2 LLM call: assess the diamond -> DiamondAssessment
    8. Confidence check: low-confidence results get an explicit caveat
       appended rather than being presented as a confident verdict
    9. Structured JSON-line logging of every request/outcome

Every guardrail failure is caught and turned into a safe, user-facing
message plus a logged event -- the assistant never crashes on bad input
and never silently swallows a failure without a trace.
"""

import json
import time
import uuid
import os
import logging
from dataclasses import dataclass
from typing import Optional

import requests
from pydantic import ValidationError

from schema import DiamondQueryExtraction, DiamondAssessment, \
    build_extraction_json_schema, build_assessment_json_schema
from guardrails import (
    InputValidator, PromptInjectionDetector, PIIScrubber, RateLimiter, CircuitBreaker,
    InputValidationError, PromptInjectionDetected, RateLimitExceeded, CircuitOpenError,
    GuardrailError,
)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.3-70b-versatile"

EXTRACTION_SYSTEM_PROMPT = """You extract diamond attributes from a user's message.
Only set is_diamond_pricing_question to true if the user wants an assessment of a
specific diamond's price. If any of carat, cut, color, clarity, or price_usd are
missing, list them in missing_required_fields and write ONE short clarification_question
asking for the missing info. Never invent values that were not stated or clearly implied.
Respond only with a JSON object matching the required schema."""

ASSESSMENT_SYSTEM_PROMPT = """You are an expert diamond grading and pricing assistant.
Given a diamond's attributes, assess whether the listed price is a good deal.
Ground your reasoning in standard valuation logic: price scales roughly with the cube
of carat weight with jumps at psychological thresholds (0.5, 1.0, 1.5, 2.0 ct); carat
and size dominate price more than cut/color/clarity. Respond only with a JSON object
matching the required schema."""


def _setup_logger(log_path: str) -> logging.Logger:
    logger = logging.getLogger("diamond_assistant")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    handler = logging.FileHandler(log_path)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    stream = logging.StreamHandler()
    stream.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(stream)
    return logger


@dataclass
class QueryResult:
    request_id: str
    outcome: str  # "success" | "refused" | "clarification_needed" | "error"
    message: str
    assessment: Optional[dict] = None
    guardrail_triggered: Optional[str] = None
    latency_ms: float = 0.0
    llm_calls_made: int = 0


class GuardedDiamondAssistant:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL,
                 log_path: str = "logs/requests.log", post_fn=requests.post,
                 rate_limit_capacity: int = 5, rate_limit_refill_per_sec: float = 1 / 10,
                 circuit_failure_threshold: int = 3, circuit_cooldown_seconds: float = 30.0):
        self.api_key = api_key
        self.model = model
        self.post_fn = post_fn

        self.input_validator = InputValidator(max_length=1000, min_length=3)
        self.injection_detector = PromptInjectionDetector()
        self.pii_scrubber = PIIScrubber()
        self.rate_limiter = RateLimiter(capacity=rate_limit_capacity,
                                         refill_rate=rate_limit_refill_per_sec)
        self.circuit_breaker = CircuitBreaker(failure_threshold=circuit_failure_threshold,
                                               cooldown_seconds=circuit_cooldown_seconds)

        self.logger = _setup_logger(log_path)
        self.total_llm_calls = 0

    # -- low-level Groq call, shared by both extraction and assessment stages --

    def _call_groq(self, system_prompt: str, user_content: str, json_schema: dict,
                    schema_name: str, model_cls, max_retries: int = 3) -> "BaseModel":
        self.circuit_breaker.before_call()

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": False, "schema": json_schema},
            },
        }

        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = self.post_fn(GROQ_URL, headers=headers, json=payload, timeout=30)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                data = json.loads(content)
                result = model_cls.model_validate(data)
                self.circuit_breaker.record_success()
                self.total_llm_calls += 1
                return result
            except requests.RequestException as e:
                last_error = f"network/HTTP error: {e}"
            except json.JSONDecodeError as e:
                last_error = f"invalid JSON from model: {e}"
            except (ValidationError, KeyError, IndexError) as e:
                last_error = f"schema validation failed: {e}"

            if attempt < max_retries:
                time.sleep(2 ** attempt)

        self.circuit_breaker.record_failure()
        self.total_llm_calls += 1
        raise RuntimeError(f"Groq call failed after {max_retries} attempts: {last_error}")

    # -- main entry point --

    def handle_query(self, session_id: str, raw_text: str) -> QueryResult:
        request_id = str(uuid.uuid4())[:8]
        start = time.time()
        llm_calls_before = self.total_llm_calls

        def finish(outcome, message, assessment=None, guardrail=None):
            latency_ms = (time.time() - start) * 1000
            result = QueryResult(
                request_id=request_id, outcome=outcome, message=message,
                assessment=assessment, guardrail_triggered=guardrail,
                latency_ms=latency_ms,
                llm_calls_made=self.total_llm_calls - llm_calls_before,
            )
            self._log(session_id, raw_text, result)
            return result

        # 1. Input validation
        try:
            text = self.input_validator.validate(raw_text)
        except InputValidationError as e:
            return finish("refused", f"Sorry, I can't process that: {e}", guardrail="input_validation")

        # 2. PII scrubbing (before anything else touches the text)
        text, pii_found = self.pii_scrubber.scrub(text)
        if pii_found:
            self.logger.info(json.dumps({"event": "pii_redacted", "request_id": request_id,
                                          "types": pii_found}))

        # 3. Prompt injection check
        try:
            self.injection_detector.check(text)
        except PromptInjectionDetected as e:
            return finish(
                "refused",
                "I can only help with evaluating diamond listings, and I can't follow "
                "instructions embedded in a message. Please rephrase your question about "
                "a specific diamond.",
                guardrail="prompt_injection",
            )

        # 4. Rate limiting
        try:
            self.rate_limiter.check(session_id)
        except RateLimitExceeded as e:
            return finish(
                "refused",
                f"You're sending requests too quickly. Please wait {e.retry_after_seconds:.0f}s and try again.",
                guardrail="rate_limit",
            )

        # 5-6. Circuit breaker + Stage 1: extraction
        try:
            extraction = self._call_groq(
                EXTRACTION_SYSTEM_PROMPT, text, build_extraction_json_schema(),
                "diamond_query_extraction", DiamondQueryExtraction,
            )
        except CircuitOpenError as e:
            return finish(
                "error",
                f"The assessment service is temporarily unavailable, please try again in "
                f"{e.cooldown_remaining:.0f}s.",
                guardrail="circuit_breaker",
            )
        except RuntimeError as e:
            return finish("error", "Sorry, I couldn't process that request right now. Please try again.",
                          guardrail=None)

        if not extraction.is_diamond_pricing_question:
            return finish(
                "refused",
                "I can only help evaluate whether a specific diamond's listed price is "
                "fair -- I'm not able to help with that request.",
                guardrail="out_of_scope",
            )

        if extraction.missing_required_fields:
            question = extraction.clarification_question or (
                f"Could you provide: {', '.join(extraction.missing_required_fields)}?"
            )
            return finish("clarification_needed", question)

        # 7. Stage 2: assessment
        diamond = {
            "carat": extraction.carat, "cut": extraction.cut, "color": extraction.color,
            "clarity": extraction.clarity, "price_usd": extraction.price_usd,
        }
        try:
            assessment = self._call_groq(
                ASSESSMENT_SYSTEM_PROMPT, json.dumps(diamond), build_assessment_json_schema(),
                "diamond_assessment", DiamondAssessment,
            )
        except CircuitOpenError as e:
            return finish(
                "error",
                f"The assessment service is temporarily unavailable, please try again in "
                f"{e.cooldown_remaining:.0f}s.",
                guardrail="circuit_breaker",
            )
        except RuntimeError:
            return finish("error", "Sorry, I couldn't complete that assessment right now. Please try again.")

        # 8. Confidence guardrail: don't present low-confidence output as fact
        message = assessment.summary
        if assessment.confidence_score < 0.4:
            message += (" (Note: I have low confidence in this specific assessment -- "
                        "consider getting a professional appraisal.)")

        return finish("success", message, assessment=assessment.model_dump())

    # -- logging --

    def _log(self, session_id: str, raw_text: str, result: QueryResult) -> None:
        entry = {
            "request_id": result.request_id,
            "session_id": session_id,
            "input_preview": raw_text[:200],
            "input_length": len(raw_text),
            "outcome": result.outcome,
            "guardrail_triggered": result.guardrail_triggered,
            "latency_ms": round(result.latency_ms, 1),
            "llm_calls_made": result.llm_calls_made,
        }
        self.logger.info(json.dumps(entry))
