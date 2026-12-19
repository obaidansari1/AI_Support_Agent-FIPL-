from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Module = Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str
    created_at: str
    client_id: str
    subject: str
    description: str
    priority: str | None = None
    module: str | None = None
    attachments_text: str | None = None


class Solvability(BaseModel):
    value: bool
    confidence: float = Field(ge=0, le=1)
    reason: str


class Clarity(BaseModel):
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None

    @model_validator(mode="after")
    def rewrite_when_unclear(self):
        if not self.is_clear and not self.suggested_rewrite:
            raise ValueError("unclear tickets need a suggested rewrite")
        return self


class Classification(BaseModel):
    module: Module


class Solution(BaseModel):
    summary: str
    steps: list[str]
    audience: Literal["client", "functional", "support", "developer"]


class TechnicalSolution(BaseModel):
    root_cause_hypothesis: str
    fix_steps: list[str]
    affected_components: list[str] = []


class Citation(BaseModel):
    source_type: Literal["ticket", "module_note"] | None = None
    id: str
    relevance: float | None = Field(default=None, ge=0, le=1)
    quote: str | None = None


class Telemetry(BaseModel):
    latency_ms: float = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    model: str


class Prediction(BaseModel):
    ticket_id: str
    solvable_by_ai: Solvability
    clarity: Clarity
    classification: Classification
    requires_technical_team: bool
    visibility: Literal["direct", "technical_restricted", "manual"]
    solution: Solution | None
    technical_solution: TechnicalSolution | None
    citations: list[Citation]
    similar_ticket_ids: list[str] = []
    confidence: float = Field(ge=0, le=1)
    telemetry: Telemetry
