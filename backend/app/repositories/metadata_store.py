from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

from google.cloud import firestore

from app.config import Settings
from app.models.schemas import ChunkRecord, DocumentRecord


class MetadataStore(ABC):
    @abstractmethod
    def save_document(self, record: DocumentRecord) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_document(self, document_id: str) -> DocumentRecord | None:
        raise NotImplementedError

    @abstractmethod
    def save_chunks(self, document_id: str, chunks: list[ChunkRecord]) -> None:
        raise NotImplementedError

    @abstractmethod
    def list_chunks(self, document_id: str) -> list[ChunkRecord]:
        raise NotImplementedError


class LocalMetadataStore(MetadataStore):
    def __init__(self, metadata_dir: Path) -> None:
        self.metadata_dir = metadata_dir
        self.documents_dir = metadata_dir / "documents"
        self.chunks_dir = metadata_dir / "chunks"
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

    def _document_path(self, document_id: str) -> Path:
        return self.documents_dir / f"{document_id}.json"

    def _chunks_path(self, document_id: str) -> Path:
        return self.chunks_dir / f"{document_id}.json"

    def save_document(self, record: DocumentRecord) -> None:
        self._document_path(record.document_id).write_text(
            record.model_dump_json(indent=2), encoding="utf-8"
        )

    def get_document(self, document_id: str) -> DocumentRecord | None:
        path = self._document_path(document_id)
        if not path.exists():
            return None
        return DocumentRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def save_chunks(self, document_id: str, chunks: list[ChunkRecord]) -> None:
        data = [chunk.model_dump(mode="json") for chunk in chunks]
        self._chunks_path(document_id).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def list_chunks(self, document_id: str) -> list[ChunkRecord]:
        path = self._chunks_path(document_id)
        if not path.exists():
            return []
        items = json.loads(path.read_text(encoding="utf-8"))
        return [ChunkRecord.model_validate(item) for item in items]


class FirestoreMetadataStore(MetadataStore):
    def __init__(self, settings: Settings) -> None:
        self.client = firestore.Client(project=settings.google_cloud_project)
        self.documents_collection = settings.firestore_documents_collection

    def save_document(self, record: DocumentRecord) -> None:
        self.client.collection(self.documents_collection).document(record.document_id).set(
            record.model_dump(mode="json")
        )

    def get_document(self, document_id: str) -> DocumentRecord | None:
        snapshot = (
            self.client.collection(self.documents_collection).document(document_id).get()
        )
        if not snapshot.exists:
            return None
        return DocumentRecord.model_validate(snapshot.to_dict())

    def save_chunks(self, document_id: str, chunks: list[ChunkRecord]) -> None:
        batch = self.client.batch()
        base_ref = (
            self.client.collection(self.documents_collection)
            .document(document_id)
            .collection("chunks")
        )
        for chunk in chunks:
            batch.set(base_ref.document(chunk.chunk_id), chunk.model_dump(mode="json"))
        batch.commit()

    def list_chunks(self, document_id: str) -> list[ChunkRecord]:
        docs = (
            self.client.collection(self.documents_collection)
            .document(document_id)
            .collection("chunks")
            .stream()
        )
        return [ChunkRecord.model_validate(doc.to_dict()) for doc in docs]


def create_metadata_store(settings: Settings) -> MetadataStore:
    if settings.metadata_backend == "firestore":
        return FirestoreMetadataStore(settings)
    return LocalMetadataStore(settings.local_metadata_dir)
