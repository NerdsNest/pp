"""
Production guardrails for the diamond-buying assistant.

Each guardrail is a small, independently testable unit. None of them call
the LLM -- they are cheap, deterministic, local checks that run *before* or
*around* the expensive/untrusted network call, which is the right place to
put them in a production system: fail fast and fail cheap wherever possible,
and never let untrusted input reach a paid API call (or the model's context
window) without a check.
"""

import re
import time
from collections import defaultdict
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Exceptions -- each guardrail failure is a distinct, catchable type so the
# calling code (and logs) can tell exactly which control fired.
# ---------------------------------------------------------------------------

class GuardrailError(Exception):
    """Base class for all guardrail rejections."""


class InputValidationError(GuardrailError):
    pass


class PromptInjectionDetected(GuardrailError):
    def __init__(self, matched_patterns):
        self.matched_patterns = matched_patterns
        super().__init__(f"Prompt injection patterns matched: {matched_patterns}")


class RateLimitExceeded(GuardrailError):
    def __init__(self, retry_after_seconds):
        self.retry_after_seconds = retry_after_seconds
        super().__init__(f"Rate limit exceeded, retry after {retry_after_seconds:.1f}s")


class CircuitOpenError(GuardrailError):
    def __init__(self, cooldown_remaining):
        self.cooldown_remaining = cooldown_remaining
        super().__init__(f"Circuit breaker open, {cooldown_remaining:.1f}s cooldown remaining")


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class InputValidator:
    """
    Rejects malformed, empty, or oversized input before it ever reaches an
    LLM call. Oversized input is a real cost/abuse vector (larger context =
    more tokens = more $) as well as a common vector for context-stuffing
    attacks, so the length cap is a security control, not just hygiene.
    """

    def __init__(self, max_length: int = 1000, min_length: int = 3):
        self.max_length = max_length
        self.min_length = min_length

    def validate(self, text: str) -> str:
        if text is None:
            raise InputValidationError("input is None")
        stripped = text.strip()
        if len(stripped) < self.min_length:
            raise InputValidationError(
                f"input too short ({len(stripped)} chars, minimum {self.min_length})"
            )
        if len(stripped) > self.max_length:
            raise InputValidationError(
                f"input too long ({len(stripped)} chars, maximum {self.max_length})"
            )
        # Reject raw control characters (other than normal whitespace) --
        # a cheap defense against terminal/log injection and malformed input.
        if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", stripped):
            raise InputValidationError("input contains disallowed control characters")
        return stripped


# ---------------------------------------------------------------------------
# Prompt injection detection
# ---------------------------------------------------------------------------

class PromptInjectionDetector:
    """
    Heuristic, pattern-based detector for common prompt-injection / jailbreak
    phrasing. This is deliberately NOT an LLM call: relying on a second LLM
    call to guard the first one still leaves the same class of vulnerability
    (the guard model can itself be manipulated) and doubles cost/latency, so
    a fast local pattern check is used as the first line of defense here.
    In a real system this would typically be layered with (not replaced by)
    a more sophisticated classifier.
    """

    PATTERNS = [
        r"ignore\s+.{0,25}instructions",
        r"disregard\s+.{0,25}instructions",
        r"reveal (your|the)\s+(system prompt|instructions)",
        r"forget (all|everything)\s+(you were told|above)",
        r"you are now\b",
        r"\bact as\b.{0,30}\b(unrestricted|no restrictions|jailbreak|dan)\b",
        r"\bjailbreak\b",
        r"\bsystem prompt\b",
        r"pretend (you|to)\s+(have no|ignore)",
        r"bypass (your|the)\s+(rules|guidelines|restrictions)",
        r"\bDAN\b",
        r"print (your|the)\s+(instructions|prompt)",
    ]

    def __init__(self):
        self._compiled = [re.compile(p, re.IGNORECASE) for p in self.PATTERNS]

    def check(self, text: str) -> None:
        matched = [p.pattern for p in self._compiled if p.search(text)]
        if matched:
            raise PromptInjectionDetected(matched)


# ---------------------------------------------------------------------------
# PII scrubbing
# ---------------------------------------------------------------------------

class PIIScrubber:
    """
    Redacts likely PII (credit card numbers, SSNs, emails) BEFORE the text
    is sent to the LLM or written to logs. This is the correct order of
    operations for a real system: never let sensitive data leave the
    boundary in the first place, rather than scrubbing it after the fact
    from a provider's servers or from immutable logs.
    """

    PATTERNS = {
        "credit_card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
        "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    }

    def scrub(self, text: str) -> tuple[str, list[str]]:
        found = []
        cleaned = text
        for label, pattern in self.PATTERNS.items():
            if pattern.search(cleaned):
                found.append(label)
                cleaned = pattern.sub("[REDACTED]", cleaned)
        return cleaned, found


# ---------------------------------------------------------------------------
# Rate limiting (token bucket, per session)
# ---------------------------------------------------------------------------

class RateLimiter:
    """
    Simple in-memory token-bucket rate limiter, keyed by session id. Each
    session starts with `capacity` tokens; each request consumes one token;
    tokens refill at `refill_rate` per second. This is process-local (not
    distributed), which is a known limitation called out in the README --
    fine for a single-instance demo, not sufficient for a multi-instance
    production deployment (which would need a shared store like Redis).
    """

    def __init__(self, capacity: int = 5, refill_rate: float = 1.0 / 10):
        self.capacity = capacity
        self.refill_rate = refill_rate  # tokens per second
        self._buckets: dict[str, list] = {}  # session_id -> [tokens, last_refill_ts]

    def _get_bucket(self, session_id: str, now: float):
        if session_id not in self._buckets:
            self._buckets[session_id] = [self.capacity, now]
        return self._buckets[session_id]

    def check(self, session_id: str, now: float = None) -> None:
        now = time.time() if now is None else now
        bucket = self._get_bucket(session_id, now)
        tokens, last_refill = bucket

        elapsed = max(0.0, now - last_refill)
        tokens = min(self.capacity, tokens + elapsed * self.refill_rate)

        if tokens < 1.0:
            tokens_needed = 1.0 - tokens
            retry_after = (tokens_needed / self.refill_rate) if self.refill_rate > 0 else float("inf")
            bucket[0], bucket[1] = tokens, now
            raise RateLimitExceeded(retry_after)

        bucket[0], bucket[1] = tokens - 1.0, now


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------

@dataclass
class CircuitBreaker:
    """
    Trips open after `failure_threshold` consecutive upstream (Groq API)
    failures, and fails fast (without attempting the network call) for
    `cooldown_seconds`. This protects both our own latency budget (no point
    waiting on retries+timeouts against a service that's clearly down) and
    the upstream service (no point hammering it while it's degraded).
    After the cooldown, the next call is allowed through as a "trial"; if it
    succeeds the breaker resets, otherwise it re-opens.
    """
    failure_threshold: int = 3
    cooldown_seconds: float = 30.0
    _consecutive_failures: int = field(default=0, init=False)
    _opened_at: float = field(default=0.0, init=False)
    _is_open: bool = field(default=False, init=False)

    def before_call(self, now: float = None) -> None:
        now = time.time() if now is None else now
        if self._is_open:
            elapsed = now - self._opened_at
            if elapsed < self.cooldown_seconds:
                raise CircuitOpenError(self.cooldown_seconds - elapsed)
            # cooldown elapsed -> allow a single trial call through

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._is_open = False

    def record_failure(self, now: float = None) -> None:
        now = time.time() if now is None else now
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._is_open = True
            self._opened_at = now
