from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import ensure_local_directories, get_settings
from app.models.schemas import (
    AskRequest,
    AskResponse,
    ExtractRequest,
    HealthResponse,
    ShipmentExtraction,
    UploadResponse,
)
from app.repositories.metadata_store import create_metadata_store
from app.services.chunking import ChunkingService
from app.services.documents import DocumentService
from app.services.extraction import ExtractionService
from app.services.graph import AskWorkflow
from app.services.llm import LLMService
from app.services.loaders import DocumentLoaderService
from app.services.retrieval import RetrievalService
from app.services.storage import StorageService
from app.services.vector_store import create_vector_store

logger = logging.getLogger(__name__)


settings = get_settings()
ensure_local_directories(settings)


@dataclass
class ServiceContainer:
    document_service: DocumentService
    retrieval_service: RetrievalService
    extraction_service: ExtractionService
    ask_workflow: AskWorkflow
    metadata_store: object


@lru_cache(maxsize=1)
def get_container() -> ServiceContainer:
    llm_service = LLMService(settings)
    metadata_store = create_metadata_store(settings)
    vector_store = create_vector_store(settings, llm_service.embeddings)
    storage_service = StorageService(settings)
    loader_service = DocumentLoaderService(settings=settings, use_docling=settings.use_docling)
    chunking_service = ChunkingService(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    document_service = DocumentService(
        storage_service=storage_service,
        loader_service=loader_service,
        chunking_service=chunking_service,
        metadata_store=metadata_store,
        vector_store=vector_store,
    )
    retrieval_service = RetrievalService(settings, metadata_store, vector_store)
    extraction_service = ExtractionService(
        metadata_store=metadata_store,
        retrieval_service=retrieval_service,
        llm_service=llm_service,
    )
    ask_workflow = AskWorkflow(
        settings=settings,
        metadata_store=metadata_store,
        retrieval_service=retrieval_service,
        llm_service=llm_service,
    )
    return ServiceContainer(
        document_service=document_service,
        retrieval_service=retrieval_service,
        extraction_service=extraction_service,
        ask_workflow=ask_workflow,
        metadata_store=metadata_store,
    )

app = FastAPI(title=settings.app_name)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", environment=settings.environment)


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    if not settings.google_api_key:
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_API_KEY is not configured.",
        )
    container = get_container()
    try:
        return await container.document_service.ingest_upload(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - integration failure path
        logger.exception("Upload failed")
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc


@app.post("/ask", response_model=AskResponse)
def ask_document(request: AskRequest) -> AskResponse:
    container = get_container()
    document = container.metadata_store.get_document(request.document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    try:
        return container.ask_workflow.invoke(request.document_id, request.question)
    except Exception as exc:  # pragma: no cover - integration failure path
        logger.exception("Ask failed")
        raise HTTPException(status_code=500, detail=f"Ask failed: {exc}") from exc


@app.post("/extract", response_model=ShipmentExtraction)
def extract_document(request: ExtractRequest) -> ShipmentExtraction:
    container = get_container()
    document = container.metadata_store.get_document(request.document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    try:
        return container.extraction_service.extract(request.document_id)
    except Exception as exc:  # pragma: no cover - integration failure path
        logger.exception("Extraction failed")
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}") from exc
