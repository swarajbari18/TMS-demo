from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from google.cloud.firestore_v1.base_query import FieldFilter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_firestore import FirestoreVectorStore

from app.config import Settings


class VectorStoreAdapter(ABC):
    @abstractmethod
    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search_with_scores(self, query: str, document_id: str, k: int) -> list[tuple[Document, float | None]]:
        raise NotImplementedError

    @abstractmethod
    def mmr_search(self, query: str, document_id: str, k: int, fetch_k: int) -> list[Document]:
        raise NotImplementedError


class LocalChromaAdapter(VectorStoreAdapter):
    def __init__(self, settings: Settings, embedding_function: Any) -> None:
        self.vector_store = Chroma(
            collection_name="tms_chunks",
            embedding_function=embedding_function,
            persist_directory=str(settings.local_chroma_dir),
        )

    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        self.vector_store.add_documents(documents=documents, ids=ids)

    def search_with_scores(
        self, query: str, document_id: str, k: int
    ) -> list[tuple[Document, float | None]]:
        results = self.vector_store.similarity_search_with_score(
            query=query, k=k, filter={"document_id": document_id}
        )
        normalized: list[tuple[Document, float | None]] = []
        for doc, raw_score in results:
            score = max(0.0, min(1.0, 1.0 / (1.0 + float(raw_score))))
            normalized.append((doc, score))
        return normalized

    def mmr_search(self, query: str, document_id: str, k: int, fetch_k: int) -> list[Document]:
        return self.vector_store.max_marginal_relevance_search(
            query=query,
            k=k,
            fetch_k=fetch_k,
            filter={"document_id": document_id},
        )


class FirestoreAdapter(VectorStoreAdapter):
    def __init__(self, settings: Settings, embedding_function: Any) -> None:
        self.vector_store = FirestoreVectorStore(
            collection=settings.firestore_vector_collection,
            embedding=embedding_function,
        )

    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        self.vector_store.add_documents(documents=documents, ids=ids)

    def search_with_scores(
        self, query: str, document_id: str, k: int
    ) -> list[tuple[Document, float | None]]:
        docs = self.vector_store.similarity_search(
            query,
            k=k,
            filters=FieldFilter("metadata.document_id", "==", document_id),
        )
        return [(doc, None) for doc in docs]

    def mmr_search(self, query: str, document_id: str, k: int, fetch_k: int) -> list[Document]:
        return self.vector_store.max_marginal_relevance_search(
            query,
            k=k,
            fetch_k=fetch_k,
            filters=FieldFilter("metadata.document_id", "==", document_id),
        )


def create_vector_store(settings: Settings, embedding_function: Any) -> VectorStoreAdapter:
    if settings.vector_backend == "firestore":
        return FirestoreAdapter(settings, embedding_function)
    return LocalChromaAdapter(settings, embedding_function)
