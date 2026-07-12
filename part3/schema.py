"""
Defines the structured output contract the LLM must satisfy.

Using pydantic gives us two things at once:
  1. A single source of truth we can turn into a JSON Schema to send to
     Groq's response_format (so the model is steered toward the right shape).
  2. A validator we run on every response ourselves, since Groq's structured
     outputs are "best effort" for most models (only openai/gpt-oss-20b/120b
     support strict constrained decoding) -- so we can never fully trust the
     raw output and must validate before using it downstream.
"""

from typing import List, Literal
from pydantic import BaseModel, Field


class DiamondAssessment(BaseModel):
    """Structured buyer-facing assessment of a single diamond listing."""

    value_assessment: Literal["undervalued", "fairly_priced", "overvalued"] = Field(
        description="Overall verdict on whether the listed price is a good deal"
    )
    confidence_score: float = Field(
        ge=0.0, le=1.0, description="Model's confidence in this assessment, 0-1"
    )
    estimated_fair_price_usd: float = Field(
        gt=0, description="The model's own estimate of a fair market price in USD"
    )
    summary: str = Field(
        min_length=10, max_length=500,
        description="2-3 sentence plain-English explanation of the verdict"
    )
    key_value_drivers: List[str] = Field(
        min_length=1, max_length=6,
        description="The attributes most responsible for this diamond's value"
    )
    risk_flags: List[str] = Field(
        default_factory=list, max_length=6,
        description="Any concerns a buyer should be aware of (empty list if none)"
    )
    recommended_action: Literal["buy", "negotiate", "pass"] = Field(
        description="A concrete recommendation for a prospective buyer"
    )


def build_groq_json_schema() -> dict:
    """
    Convert the pydantic model into the JSON Schema shape Groq's
    response_format={"type": "json_schema", ...} expects. Groq's structured
    outputs require every property to be listed as required and
    additionalProperties to be explicitly false, even fields with defaults.
    """
    schema = DiamondAssessment.model_json_schema()
    schema["additionalProperties"] = False
    schema["required"] = list(schema["properties"].keys())
    return schema
