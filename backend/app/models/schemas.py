from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    chunk_index: int
    chunk_type: Literal["text", "field", "table", "page_summary"]
    text: str
    search_text: str
    page: int | None = None
    section_title: str | None = None
    field_name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    document_id: str
    filename: str
    content_type: str | None = None
    document_type: str
    storage_path: str
    status: Literal["processed", "failed"]
    created_at: datetime
    chunk_count: int = 0
    chunk_type_counts: dict[str, int] = Field(default_factory=dict)
    parse_strategy: str | None = None


class SourceSnippet(BaseModel):
    chunk_id: str
    text: str
    page: int | None = None
    section_title: str | None = None
    chunk_type: str
    score: float | None = None


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    document_type: str
    status: str
    chunk_count: int
    parse_strategy: str | None = None


class AskRequest(BaseModel):
    document_id: str
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceSnippet]
    confidence_score: float
    confidence_label: Literal["high", "medium", "low"]
    guardrail_decision: Literal["answered", "not_found_in_document", "low_confidence_refusal"]
    normalized_question: str


class ExtractRequest(BaseModel):
    document_id: str


class ShipmentExtraction(BaseModel):
    shipment_id: str | None = None
    shipper: str | None = None
    consignee: str | None = None
    pickup_datetime: str | None = None
    delivery_datetime: str | None = None
    equipment_type: str | None = None
    mode: str | None = None
    rate: str | None = None
    currency: str | None = None
    weight: str | None = None
    carrier_name: str | None = None


class EvidenceGrade(BaseModel):
    sufficient: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    missing_information: list[str] = Field(default_factory=list)


class EvidenceGradeRaw(BaseModel):
    sufficient: bool
    confidence: float
    reasoning: str
    missing_information: list[str] = Field(default_factory=list)


class QueryRewrite(BaseModel):
    rewritten_question: str
    rationale: str


class AnswerSynthesis(BaseModel):
    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    answer_coverage: float = Field(ge=0.0, le=1.0)
    should_refuse: bool = False
    refusal_reason: str | None = None


class AnswerSynthesisRaw(BaseModel):
    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    answer_coverage: float
    should_refuse: bool = False
    refusal_reason: str | None = None


class HealthResponse(BaseModel):
    status: str
    environment: str
