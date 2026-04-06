from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.models.schemas import (
    AnswerSynthesis,
    AnswerSynthesisRaw,
    AskResponse,
    EvidenceGrade,
    EvidenceGradeRaw,
    QueryRewrite,
    SourceSnippet,
)
from app.repositories.metadata_store import MetadataStore
from app.services.llm import LLMService
from app.services.retrieval import RetrievalResult, RetrievalService


class AskState(TypedDict, total=False):
    document_id: str
    question: str
    normalized_question: str
    retrieval_result: RetrievalResult
    retry_count: int
    evidence_grade: EvidenceGrade
    response: AskResponse


class AskWorkflow:
    def __init__(
        self,
        settings: Settings,
        metadata_store: MetadataStore,
        retrieval_service: RetrievalService,
        llm_service: LLMService,
    ) -> None:
        self.settings = settings
        self.metadata_store = metadata_store
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service
        self.graph = self._build_graph()

    def invoke(self, document_id: str, question: str) -> AskResponse:
        state: AskState = {
            "document_id": document_id,
            "question": question,
            "retry_count": 0,
        }
        result = self.graph.invoke(state)
        return result["response"]

    def _build_graph(self):
        workflow = StateGraph(AskState)
        workflow.add_node("retrieve_candidates", self._retrieve_candidates)
        workflow.add_node("grade_evidence", self._grade_evidence)
        workflow.add_node("rewrite_question", self._rewrite_question)
        workflow.add_node("generate_answer", self._generate_answer)

        workflow.add_edge(START, "retrieve_candidates")
        workflow.add_edge("retrieve_candidates", "grade_evidence")
        workflow.add_conditional_edges(
            "grade_evidence",
            self._route_after_grading,
            {
                "rewrite_question": "rewrite_question",
                "generate_answer": "generate_answer",
            },
        )
        workflow.add_edge("rewrite_question", "retrieve_candidates")
        workflow.add_edge("generate_answer", END)
        return workflow.compile()

    def _retrieve_candidates(self, state: AskState) -> AskState:
        question = state["question"]
        retrieval_result = self.retrieval_service.retrieve(state["document_id"], question)
        return {
            **state,
            "normalized_question": retrieval_result.normalized_question,
            "retrieval_result": retrieval_result,
        }

    def _grade_evidence(self, state: AskState) -> AskState:
        retrieval_result = state["retrieval_result"]
        if not retrieval_result.candidates:
            evidence_grade = EvidenceGrade(
                sufficient=False,
                confidence=0.0,
                reasoning="No relevant chunks were retrieved.",
                missing_information=["No supporting evidence found in the document."],
            )
            return {**state, "evidence_grade": evidence_grade}

        heuristic_score = retrieval_result.candidates[0].rerank_score
        if heuristic_score is None:
            heuristic_score = retrieval_result.candidates[0].fused_score

        if heuristic_score < self.settings.rerank_threshold:
            evidence_grade = EvidenceGrade(
                sufficient=False,
                confidence=max(0.0, min(1.0, heuristic_score)),
                reasoning="Top evidence is below the relevance threshold.",
                missing_information=["The retrieved evidence is too weak to support an answer."],
            )
            return {**state, "evidence_grade": evidence_grade}

        context = self._format_evidence(retrieval_result)
        prompt = (
            "You are grading whether the evidence is sufficient to answer a question about a logistics document.\n"
            "Only mark sufficient if the answer can be directly grounded in the evidence.\n"
            "confidence must be a decimal between 0.0 and 1.0 inclusive.\n"
            "Never use a 1-5 scale and never use percentages.\n\n"
            f"Question:\n{state['question']}\n\nEvidence:\n{context}"
        )
        structured_llm = self.llm_service.chat_model.with_structured_output(
            EvidenceGradeRaw,
            method="json_schema",
        )
        evidence_grade_raw: EvidenceGradeRaw = structured_llm.invoke(prompt)
        evidence_grade = self._normalize_evidence_grade(evidence_grade_raw)
        return {**state, "evidence_grade": evidence_grade}

    def _rewrite_question(self, state: AskState) -> AskState:
        if state.get("retry_count", 0) >= 1:
            return state

        prompt = (
            "Rewrite the question for document retrieval in logistics/TMS context.\n"
            "Preserve meaning, add useful aliases, and keep it concise.\n\n"
            f"Original question: {state['question']}"
        )
        structured_llm = self.llm_service.chat_model.with_structured_output(
            QueryRewrite,
            method="json_schema",
        )
        rewrite: QueryRewrite = structured_llm.invoke(prompt)
        return {
            **state,
            "question": rewrite.rewritten_question,
            "retry_count": state.get("retry_count", 0) + 1,
        }

    def _generate_answer(self, state: AskState) -> AskState:
        retrieval_result = state["retrieval_result"]
        evidence_grade = state["evidence_grade"]

        if not evidence_grade.sufficient:
            response = AskResponse(
                answer="Not found in document.",
                sources=[],
                confidence_score=max(0.0, min(1.0, evidence_grade.confidence)),
                confidence_label="low",
                guardrail_decision="not_found_in_document",
                normalized_question=state.get("normalized_question", state["question"]),
            )
            return {**state, "response": response}

        context = self._format_evidence(retrieval_result)
        prompt = (
            "Answer the question only from the evidence below.\n"
            "If the evidence is insufficient, set should_refuse to true.\n"
            "Use the chunk ids exactly as provided.\n\n"
            "answer_coverage must be a decimal between 0.0 and 1.0 inclusive.\n"
            "Never use percentages.\n\n"
            f"Question:\n{state['question']}\n\nEvidence:\n{context}"
        )

        structured_llm = self.llm_service.chat_model.with_structured_output(
            AnswerSynthesisRaw,
            method="json_schema",
        )
        synthesis_raw: AnswerSynthesisRaw = structured_llm.invoke(prompt)
        synthesis = self._normalize_answer_synthesis(synthesis_raw)
        score = self._compute_confidence(retrieval_result, synthesis)

        if synthesis.should_refuse or score < self.settings.answer_confidence_threshold:
            response = AskResponse(
                answer="Not found in document.",
                sources=[],
                confidence_score=score,
                confidence_label="low",
                guardrail_decision="low_confidence_refusal",
                normalized_question=state.get("normalized_question", state["question"]),
            )
            return {**state, "response": response}

        source_lookup = {chunk.chunk_id: chunk for chunk in retrieval_result.evidence_chunks}
        sources = []
        for chunk_id in synthesis.cited_chunk_ids:
            chunk = source_lookup.get(chunk_id)
            if not chunk:
                continue
            candidate = next(
                (candidate for candidate in retrieval_result.candidates if candidate.chunk.chunk_id == chunk_id),
                None,
            )
            sources.append(
                SourceSnippet(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text[:500],
                    page=chunk.page,
                    section_title=chunk.section_title,
                    chunk_type=chunk.chunk_type,
                    score=candidate.rerank_score if candidate else None,
                )
            )

        confidence_label = "high" if score >= 0.8 else "medium"
        response = AskResponse(
            answer=synthesis.answer,
            sources=sources[: self.settings.rerank_top_n],
            confidence_score=score,
            confidence_label=confidence_label,
            guardrail_decision="answered",
            normalized_question=state.get("normalized_question", state["question"]),
        )
        return {**state, "response": response}

    def _route_after_grading(self, state: AskState) -> str:
        evidence_grade = state["evidence_grade"]
        if evidence_grade.sufficient:
            return "generate_answer"
        if state.get("retry_count", 0) < 1:
            return "rewrite_question"
        return "generate_answer"

    @staticmethod
    def _format_evidence(retrieval_result: RetrievalResult) -> str:
        sections = []
        for chunk in retrieval_result.evidence_chunks[:10]:
            sections.append(
                f"[chunk_id={chunk.chunk_id} page={chunk.page} type={chunk.chunk_type}]\n{chunk.text}"
            )
        return "\n\n".join(sections)

    @staticmethod
    def _compute_confidence(
        retrieval_result: RetrievalResult, synthesis: AnswerSynthesis
    ) -> float:
        top_candidate = retrieval_result.candidates[0] if retrieval_result.candidates else None
        retrieval_component = top_candidate.dense_score if top_candidate and top_candidate.dense_score is not None else 0.65
        rerank_component = top_candidate.rerank_score if top_candidate and top_candidate.rerank_score is not None else min(
            1.0, top_candidate.fused_score * 10 if top_candidate else 0.0
        )

        cited = set(synthesis.cited_chunk_ids)
        agreement = min(1.0, len(cited) / 2.0) if cited else 0.0
        coverage = synthesis.answer_coverage

        score = (
            0.35 * retrieval_component
            + 0.30 * rerank_component
            + 0.20 * agreement
            + 0.15 * coverage
        )
        return round(max(0.0, min(1.0, score)), 3)

    @staticmethod
    def _normalize_fraction(value: float) -> float:
        if value < 0:
            return 0.0
        if value <= 1.0:
            return float(value)
        if value <= 10.0:
            return float(value) / 10.0
        if value <= 100.0:
            return float(value) / 100.0
        return 1.0

    def _normalize_evidence_grade(self, raw: EvidenceGradeRaw) -> EvidenceGrade:
        return EvidenceGrade(
            sufficient=raw.sufficient,
            confidence=self._normalize_fraction(raw.confidence),
            reasoning=raw.reasoning,
            missing_information=raw.missing_information,
        )

    def _normalize_answer_synthesis(self, raw: AnswerSynthesisRaw) -> AnswerSynthesis:
        return AnswerSynthesis(
            answer=raw.answer,
            cited_chunk_ids=raw.cited_chunk_ids,
            answer_coverage=self._normalize_fraction(raw.answer_coverage),
            should_refuse=raw.should_refuse,
            refusal_reason=raw.refusal_reason,
        )
