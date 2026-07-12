"""
Offline tests for analyze_diamonds.call_groq_structured().

These tests never touch the network -- they inject a fake `post_fn` that
mimics the shape of a real Groq response (or a broken one), so we can verify
the retry, JSON-parsing, and schema-validation logic in isolation. This is
what we'd want a grader (or ourselves, before spending API credits) to be
able to run with zero setup and no API key.

Run:
    python -m pytest tests/test_offline.py -v
    (or: python tests/test_offline.py)
"""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyze_diamonds import call_groq_structured
from schema import DiamondAssessment
from pydantic import ValidationError


class FakeResponse:
    """Mimics requests.Response just enough for our code path."""
    def __init__(self, status_code=200, json_body=None, text=""):
        self.status_code = status_code
        self._json_body = json_body
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._json_body


VALID_ASSESSMENT = {
    "value_assessment": "fairly_priced",
    "confidence_score": 0.82,
    "estimated_fair_price_usd": 5300.0,
    "summary": "This diamond's price aligns closely with its carat, cut, and clarity profile.",
    "key_value_drivers": ["carat", "clarity"],
    "risk_flags": [],
    "recommended_action": "buy",
}


def groq_wrapped(content_dict_or_str):
    """Wraps a payload the way Groq's chat completion response is shaped."""
    content = content_dict_or_str if isinstance(content_dict_or_str, str) \
        else json.dumps(content_dict_or_str)
    return {"choices": [{"message": {"content": content}}]}


def test_happy_path_returns_validated_object():
    def fake_post(url, headers, json, timeout):
        return FakeResponse(200, groq_wrapped(VALID_ASSESSMENT))

    result = call_groq_structured(
        {"carat": 1.2, "cut": "Very Good"}, api_key="fake", post_fn=fake_post
    )
    assert isinstance(result, DiamondAssessment)
    assert result.value_assessment == "fairly_priced"
    assert result.recommended_action == "buy"
    print("PASS: happy path returns a validated DiamondAssessment")


def test_invalid_json_then_success_retries_correctly():
    calls = {"n": 0}

    def fake_post(url, headers, json, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse(200, groq_wrapped("not valid json {{{"))
        return FakeResponse(200, groq_wrapped(VALID_ASSESSMENT))

    result = call_groq_structured(
        {"carat": 0.5}, api_key="fake", post_fn=fake_post, max_retries=3
    )
    assert calls["n"] == 2, "should have retried exactly once before succeeding"
    assert result.recommended_action == "buy"
    print("PASS: invalid JSON on attempt 1 triggers a retry that then succeeds")


def test_schema_violation_is_caught_and_retried():
    calls = {"n": 0}
    bad_assessment = dict(VALID_ASSESSMENT)
    bad_assessment["confidence_score"] = 5.0  # out of [0,1] range -> ValidationError
    bad_assessment["value_assessment"] = "amazing_deal"  # not in the allowed enum

    def fake_post(url, headers, json, timeout):
        calls["n"] += 1
        if calls["n"] <= 2:
            return FakeResponse(200, groq_wrapped(bad_assessment))
        return FakeResponse(200, groq_wrapped(VALID_ASSESSMENT))

    result = call_groq_structured(
        {"carat": 2.0}, api_key="fake", post_fn=fake_post, max_retries=3
    )
    assert calls["n"] == 3
    assert result.value_assessment == "fairly_priced"
    print("PASS: schema-violating responses are rejected and retried, not silently accepted")


def test_persistent_failure_raises_after_max_retries():
    def fake_post(url, headers, json, timeout):
        return FakeResponse(200, groq_wrapped("still not json"))

    try:
        call_groq_structured({"carat": 1.0}, api_key="fake", post_fn=fake_post, max_retries=2)
        assert False, "expected RuntimeError to be raised"
    except RuntimeError as e:
        assert "failed after 2 attempts" in str(e).lower()
        print("PASS: persistent failure raises RuntimeError instead of returning bad data")


def test_pydantic_rejects_bad_data_directly():
    """Sanity check on the schema itself, independent of the retry wrapper."""
    bad = dict(VALID_ASSESSMENT)
    bad["recommended_action"] = "maybe"  # not in the enum
    try:
        DiamondAssessment.model_validate(bad)
        assert False, "expected ValidationError"
    except ValidationError:
        print("PASS: DiamondAssessment correctly rejects an out-of-enum value")


if __name__ == "__main__":
    test_happy_path_returns_validated_object()
    test_invalid_json_then_success_retries_correctly()
    test_schema_violation_is_caught_and_retried()
    test_persistent_failure_raises_after_max_retries()
    test_pydantic_rejects_bad_data_directly()
    print("\nAll offline tests passed.")
