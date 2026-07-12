"""
Structured output contracts for the two-stage pipeline:

  Stage 1 (extract): free-text user query -> DiamondQueryExtraction
      Decides whether the query is even in-scope, pulls out whatever
      diamond attributes it can find, and reports what's missing rather
      than guessing -- this is the model's own "I don't know" hatch, which
      is itself a guardrail against hallucinated attribute values.

  Stage 2 (assess): complete diamond attributes -> DiamondAssessment
      Same contract as Part 3, reused here unchanged.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class DiamondQueryExtraction(BaseModel):
    """Result of asking the LLM to interpret a free-text user query."""

    is_diamond_pricing_question: bool = Field(
        description="True only if the user is asking to evaluate/price a specific diamond"
    )
    carat: Optional[float] = Field(default=None, gt=0)
    cut: Optional[Literal["Fair", "Good", "Very Good", "Premium", "Ideal"]] = None
    color: Optional[Literal["J", "I", "H", "G", "F", "E", "D"]] = None
    clarity: Optional[Literal["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]] = None
    price_usd: Optional[float] = Field(default=None, gt=0)
    missing_required_fields: List[str] = Field(
        default_factory=list,
        description="Which of [carat, cut, color, clarity, price_usd] the user did not provide"
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="A single question to ask the user if fields are missing; "
                    "null if nothing is missing or the query is out of scope"
    )


class DiamondAssessment(BaseModel):
    """Structured buyer-facing assessment of a single diamond listing. (Same contract as Part 3.)"""

    value_assessment: Literal["undervalued", "fairly_priced", "overvalued"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    estimated_fair_price_usd: float = Field(gt=0)
    summary: str = Field(min_length=10, max_length=500)
    key_value_drivers: List[str] = Field(min_length=1, max_length=6)
    risk_flags: List[str] = Field(default_factory=list, max_length=6)
    recommended_action: Literal["buy", "negotiate", "pass"]


def _to_groq_schema(pydantic_model: type[BaseModel]) -> dict:
    schema = pydantic_model.model_json_schema()
    schema["additionalProperties"] = False
    schema["required"] = list(schema["properties"].keys())
    return schema


def build_extraction_json_schema() -> dict:
    return _to_groq_schema(DiamondQueryExtraction)


def build_assessment_json_schema() -> dict:
    return _to_groq_schema(DiamondAssessment)
