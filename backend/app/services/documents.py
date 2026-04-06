from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timezone

from langchain_core.documents import Document

from app.models.schemas import ChunkRecord, DocumentRecord, UploadResponse
from app.repositories.metadata_store import MetadataStore
from app.services.chunking import ChunkingService
from app.services.domain import detect_document_type
from app.services.loaders import DocumentLoaderService
from app.services.storage import StorageService
from app.services.vector_store import VectorStoreAdapter

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(
        self,
        storage_service: StorageService,
        loader_service: DocumentLoaderService,
        chunking_service: ChunkingService,
        metadata_store: MetadataStore,
        vector_store: VectorStoreAdapter,
    ) -> None:
        self.storage_service = storage_service
        self.loader_service = loader_service
        self.chunking_service = chunking_service
        self.metadata_store = metadata_store
        self.vector_store = vector_store

    async def ingest_upload(self, upload_file) -> UploadResponse:
        stored_upload = await self.storage_service.save_upload(upload_file)
        logger.info("Stored upload %s at %s", stored_upload.document_id, stored_upload.storage_path)
        loaded_bundle = self.loader_service.load(stored_upload.local_path)
        logger.info(
            "Loaded %s documents for %s using %s",
            len(loaded_bundle.documents),
            stored_upload.document_id,
            loaded_bundle.strategy,
        )
        sample_text = "\n".join(doc.page_content for doc in loaded_bundle.documents[:2])[:3000]
        document_type = detect_document_type(stored_upload.original_filename, sample_text)
        chunks = self.chunking_service.chunk_documents(
            documents=loaded_bundle.documents,
            document_id=stored_upload.document_id,
            document_type=document_type,
            parse_strategy=loaded_bundle.strategy,
        )
        logger.info(
            "Chunked document %s into %s chunks as %s",
            stored_upload.document_id,
            len(chunks),
            document_type,
        )

        langchain_documents = [self._chunk_to_document(chunk) for chunk in chunks]
        logger.info("Writing %s chunks to vector store for %s", len(langchain_documents), stored_upload.document_id)
        self.vector_store.add_documents(langchain_documents, ids=[chunk.chunk_id for chunk in chunks])
        logger.info("Saved vector store chunks for %s", stored_upload.document_id)
        self.metadata_store.save_chunks(stored_upload.document_id, chunks)
        logger.info("Saved metadata chunks for %s", stored_upload.document_id)

        chunk_counts = Counter(chunk.chunk_type for chunk in chunks)
        record = DocumentRecord(
            document_id=stored_upload.document_id,
            filename=stored_upload.original_filename,
            content_type=stored_upload.content_type,
            document_type=document_type,
            storage_path=stored_upload.storage_path,
            status="processed",
            created_at=datetime.now(timezone.utc),
            chunk_count=len(chunks),
            chunk_type_counts=dict(chunk_counts),
            parse_strategy=loaded_bundle.strategy,
        )
        self.metadata_store.save_document(record)
        logger.info("Saved document record for %s", stored_upload.document_id)
        return UploadResponse(
            document_id=record.document_id,
            filename=record.filename,
            document_type=record.document_type,
            status=record.status,
            chunk_count=record.chunk_count,
            parse_strategy=record.parse_strategy,
        )

    @staticmethod
    def _chunk_to_document(chunk: ChunkRecord) -> Document:
        metadata = {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "chunk_type": chunk.chunk_type,
            "page": chunk.page,
            "section_title": chunk.section_title,
            "field_name": chunk.field_name,
        }
        return Document(page_content=chunk.search_text, metadata=metadata)
