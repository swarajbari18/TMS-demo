from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from langchain_core.documents import Document
from langchain_community.document_compressors import FlashrankRerank
from langchain_community.retrievers import BM25Retriever

from app.config import Settings
from app.models.schemas import ChunkRecord
from app.repositories.metadata_store import MetadataStore
from app.services.domain import classify_query_shape, normalize_question
from app.services.vector_store import VectorStoreAdapter


@dataclass
class RetrievalCandidate:
    chunk: ChunkRecord
    dense_rank: int | None = None
    dense_score: float | None = None
    lexical_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None


@dataclass
class RetrievalResult:
    normalized_question: str
    query_shape: str
    candidates: list[RetrievalCandidate] = field(default_factory=list)
    evidence_chunks: list[ChunkRecord] = field(default_factory=list)


class RetrievalService:
    def __init__(
        self,
        settings: Settings,
        metadata_store: MetadataStore,
        vector_store: VectorStoreAdapter,
    ) -> None:
        self.settings = settings
        self.metadata_store = metadata_store
        self.vector_store = vector_store
        self.reranker = FlashrankRerank(top_n=settings.rerank_top_n)

    def retrieve(self, document_id: str, question: str) -> RetrievalResult:
        chunks = self.metadata_store.list_chunks(document_id)
        normalized_question = normalize_question(question)
        query_shape = classify_query_shape(question)

        if not chunks:
            return RetrievalResult(
                normalized_question=normalized_question, query_shape=query_shape
            )

        searchable_chunks = [chunk for chunk in chunks if chunk.chunk_type != "page_summary"]
        chunk_lookup = {chunk.chunk_id: chunk for chunk in chunks}

        dense_scored = self.vector_store.search_with_scores(
            normalized_question, document_id, self.settings.retrieval_k
        )
        dense_docs = self.vector_store.mmr_search(
            normalized_question,
            document_id,
            self.settings.retrieval_k,
            self.settings.retrieval_fetch_k,
        )

        bm25_docs = self._run_bm25(searchable_chunks, normalized_question)
        candidates = self._fuse_candidates(dense_scored, dense_docs, bm25_docs, chunk_lookup)
        reranked = self._rerank(normalized_question, candidates)
        evidence_chunks = self._expand_neighbors(reranked, chunk_lookup)

        return RetrievalResult(
            normalized_question=normalized_question,
            query_shape=query_shape,
            candidates=reranked,
            evidence_chunks=evidence_chunks,
        )

    def _run_bm25(self, chunks: list[ChunkRecord], question: str) -> list[Document]:
        documents = [
            Document(
                page_content=chunk.search_text,
                metadata={"chunk_id": chunk.chunk_id},
            )
            for chunk in chunks
        ]
        retriever = BM25Retriever.from_documents(documents)
        retriever.k = self.settings.retrieval_k
        return retriever.invoke(question)

    def _fuse_candidates(
        self,
        dense_scored: list[tuple[Document, float | None]],
        dense_docs: list[Document],
        bm25_docs: list[Document],
        chunk_lookup: dict[str, ChunkRecord],
    ) -> list[RetrievalCandidate]:
        merged: dict[str, RetrievalCandidate] = {}

        def ensure(chunk_id: str) -> RetrievalCandidate:
            if chunk_id not in merged:
                merged[chunk_id] = RetrievalCandidate(chunk=chunk_lookup[chunk_id])
            return merged[chunk_id]

        for rank, (doc, score) in enumerate(dense_scored, start=1):
            chunk_id = str(doc.metadata["chunk_id"])
            candidate = ensure(chunk_id)
            candidate.dense_rank = rank
            candidate.dense_score = score
            candidate.fused_score += 1.0 / (60.0 + rank)

        for rank, doc in enumerate(dense_docs, start=1):
            chunk_id = str(doc.metadata["chunk_id"])
            candidate = ensure(chunk_id)
            candidate.fused_score += 1.0 / (60.0 + rank)
            if candidate.dense_rank is None:
                candidate.dense_rank = rank

        for rank, doc in enumerate(bm25_docs, start=1):
            chunk_id = str(doc.metadata["chunk_id"])
            candidate = ensure(chunk_id)
            candidate.lexical_rank = rank
            candidate.fused_score += 1.0 / (60.0 + rank)

        return sorted(merged.values(), key=lambda item: item.fused_score, reverse=True)

    def _rerank(
        self, question: str, candidates: list[RetrievalCandidate]
    ) -> list[RetrievalCandidate]:
        if not candidates:
            return []

        docs = [
            Document(
                page_content=candidate.chunk.search_text,
                metadata={"chunk_id": candidate.chunk.chunk_id},
            )
            for candidate in candidates[: max(self.settings.retrieval_fetch_k, 10)]
        ]

        reranked_docs = self.reranker.compress_documents(documents=docs, query=question)
        rerank_order = {
            str(doc.metadata["chunk_id"]): (
                index + 1,
                float(doc.metadata.get("relevance_score", 1.0 / (index + 1))),
            )
            for index, doc in enumerate(reranked_docs)
        }

        for candidate in candidates:
            if candidate.chunk.chunk_id in rerank_order:
                rank, score = rerank_order[candidate.chunk.chunk_id]
                candidate.rerank_score = score
                candidate.fused_score += 0.2 * (1.0 / (10.0 + rank))

        return sorted(
            candidates,
            key=lambda item: (
                item.rerank_score if item.rerank_score is not None else -1.0,
                item.fused_score,
            ),
            reverse=True,
        )

    def _expand_neighbors(
        self, candidates: list[RetrievalCandidate], chunk_lookup: dict[str, ChunkRecord]
    ) -> list[ChunkRecord]:
        selected_ids: list[str] = []
        for candidate in candidates[: self.settings.rerank_top_n]:
            selected_ids.append(candidate.chunk.chunk_id)
            current_index = candidate.chunk.chunk_index
            for neighbor_index in (current_index - 1, current_index + 1):
                for chunk in chunk_lookup.values():
                    if chunk.chunk_index == neighbor_index and chunk.document_id == candidate.chunk.document_id:
                        selected_ids.append(chunk.chunk_id)

        seen: set[str] = set()
        evidence_chunks: list[ChunkRecord] = []
        for chunk_id in selected_ids:
            if chunk_id in seen or chunk_id not in chunk_lookup:
                continue
            seen.add(chunk_id)
            evidence_chunks.append(chunk_lookup[chunk_id])
        return evidence_chunks
