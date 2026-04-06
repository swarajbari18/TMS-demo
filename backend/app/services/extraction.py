from __future__ import annotations

import re
from dataclasses import dataclass

from dateutil import parser as date_parser

from app.models.schemas import ShipmentExtraction
from app.repositories.metadata_store import MetadataStore
from app.services.domain import FIELD_HINTS, build_field_harvest_query, normalize_loose_value
from app.services.llm import LLMService
from app.services.retrieval import RetrievalService


@dataclass
class ExtractionService:
    metadata_store: MetadataStore
    retrieval_service: RetrievalService
    llm_service: LLMService

    def extract(self, document_id: str) -> ShipmentExtraction:
        chunks = self.metadata_store.list_chunks(document_id)
        if not chunks:
            raise ValueError("Document not found")

        evidence_sections: list[str] = []
        for field_name in ShipmentExtraction.model_fields.keys():
            snippets = self._find_field_snippets(chunks, field_name)
            retrieval = self.retrieval_service.retrieve(document_id, build_field_harvest_query(field_name))
            snippets.extend(chunk.text for chunk in retrieval.evidence_chunks[:2])
            compact = "\n".join(dict.fromkeys(snippets))[:1200]
            evidence_sections.append(f"{field_name}:\n{compact or 'No direct evidence found.'}")

        evidence_blob = "\n\n".join(evidence_sections)
        prompt = (
            "Extract shipment fields from the evidence below.\n"
            "Return null for any missing field. Do not guess.\n\n"
            f"{evidence_blob}"
        )

        structured_llm = self.llm_service.chat_model.with_structured_output(
            ShipmentExtraction,
            method="json_schema",
        )
        result: ShipmentExtraction = structured_llm.invoke(prompt)
        return self._normalize_extraction(result)

    def _find_field_snippets(self, chunks, field_name: str) -> list[str]:
        hints = FIELD_HINTS.get(field_name, [])
        snippets: list[str] = []
        for chunk in chunks:
            haystack = chunk.text.lower()
            if any(hint in haystack for hint in hints):
                snippets.append(chunk.text)
        return snippets[:6]

    def _normalize_extraction(self, extraction: ShipmentExtraction) -> ShipmentExtraction:
        data = extraction.model_dump()
        for key, value in data.items():
            data[key] = normalize_loose_value(value)

        for key in ("pickup_datetime", "delivery_datetime"):
            if data.get(key):
                try:
                    data[key] = date_parser.parse(data[key]).isoformat()
                except (ValueError, TypeError, OverflowError):
                    pass

        if data.get("rate"):
            money_match = re.search(r"([A-Z]{3})?\s*([$]?\s*\d[\d,]*(?:\.\d+)?)", data["rate"])
            if money_match:
                if not data.get("currency") and money_match.group(1):
                    data["currency"] = money_match.group(1)
                data["rate"] = money_match.group(2).replace(" ", "")

        if data.get("rate") and not data.get("currency") and "$" in data["rate"]:
            data["currency"] = "USD"

        if data.get("weight"):
            weight_match = re.search(r"(\d[\d,]*(?:\.\d+)?\s*(?:lb|lbs|kg|kgs|pounds)?)", data["weight"], re.I)
            if weight_match:
                data["weight"] = weight_match.group(1)

        return ShipmentExtraction.model_validate(data)
