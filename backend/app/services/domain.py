from __future__ import annotations

import re
from collections import Counter


QUERY_SYNONYMS = {
    "pickup": ["pu", "pick up", "origin appointment"],
    "delivery": ["del", "drop", "destination appointment"],
    "consignee": ["receiver", "delivery location", "del to"],
    "shipper": ["consignor", "pickup location", "ship from"],
    "carrier rate": ["rate", "freight rate", "linehaul", "agreed rate"],
    "equipment type": ["equipment", "trailer type", "equipment required"],
    "shipment_id": ["shipment id", "load id", "reference number", "bol number"],
}


DOCUMENT_TYPE_KEYWORDS = {
    "rate_confirmation": ["rate confirmation", "carrier rate", "linehaul", "load tender"],
    "bill_of_lading": ["bill of lading", "bol", "shipper", "consignee"],
    "shipment_instructions": ["shipment instructions", "special instructions", "pickup instructions"],
    "invoice": ["invoice", "bill to", "invoice number", "payment due"],
}


FIELD_HINTS = {
    "shipment_id": ["shipment id", "load id", "reference", "pro number", "bol", "shipment #"],
    "shipper": ["shipper", "ship from", "consignor", "origin"],
    "consignee": ["consignee", "deliver to", "receiver", "destination"],
    "pickup_datetime": ["pickup", "pick up", "pickup date", "pickup time", "pu date"],
    "delivery_datetime": ["delivery", "drop", "delivery date", "delivery time", "del date"],
    "equipment_type": ["equipment", "trailer", "equipment type", "truck type"],
    "mode": ["mode", "service type", "transport mode", "ltl", "ftl", "truckload"],
    "rate": ["rate", "linehaul", "freight rate", "agreed rate", "amount"],
    "currency": ["usd", "cad", "currency", "$"],
    "weight": ["weight", "gross weight", "lbs", "lb", "kg"],
    "carrier_name": ["carrier", "carrier name", "motor carrier"],
}


def normalize_question(question: str) -> str:
    normalized = " ".join(question.strip().split())
    lower_question = normalized.lower()
    expansions: list[str] = []

    for canonical, aliases in QUERY_SYNONYMS.items():
        if canonical in lower_question or any(alias in lower_question for alias in aliases):
            expansions.append(canonical)
            expansions.extend(aliases)

    if not expansions:
        return normalized

    suffix = " ".join(dict.fromkeys(expansions))
    return f"{normalized}\nRelevant logistics aliases: {suffix}"


def classify_query_shape(question: str) -> str:
    lower_question = question.lower()
    if any(token in lower_question for token in ["table", "row", "line item"]):
        return "table_lookup"
    if any(token in lower_question for token in ["who", "what is", "when is", "rate", "pickup", "delivery"]):
        return "field_lookup"
    return "general"


def detect_document_type(filename: str, sample_text: str) -> str:
    haystack = f"{filename}\n{sample_text}".lower()
    scores = Counter()
    for document_type, keywords in DOCUMENT_TYPE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in haystack:
                scores[document_type] += 1
    if not scores:
        return "unknown"
    return scores.most_common(1)[0][0]


def build_field_harvest_query(field_name: str) -> str:
    hints = FIELD_HINTS.get(field_name, [])
    return f"{field_name.replace('_', ' ')} {' '.join(hints)}".strip()


def normalize_loose_value(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = re.sub(r"\s+", " ", value).strip()
    return stripped or None
