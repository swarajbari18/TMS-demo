from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str
    environment: str
    host: str
    port: int
    allowed_origins: list[str]
    google_api_key: str | None
    google_cloud_project: str | None
    gcs_bucket: str | None
    firestore_vector_collection: str
    firestore_documents_collection: str
    local_data_dir: Path
    local_upload_dir: Path
    local_metadata_dir: Path
    local_chroma_dir: Path
    docling_artifacts_path: Path
    vector_backend: str
    metadata_backend: str
    storage_backend: str
    chunk_size: int
    chunk_overlap: int
    retrieval_k: int
    retrieval_fetch_k: int
    rerank_top_n: int
    answer_confidence_threshold: float
    rerank_threshold: float
    use_docling: bool
    gemini_chat_model: str
    gemini_embedding_model: str
    embedding_dimensions: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    base_dir = Path(__file__).resolve().parents[2]
    local_data_dir = Path(os.getenv("LOCAL_DATA_DIR", base_dir / "data")).resolve()
    local_upload_dir = Path(os.getenv("LOCAL_UPLOAD_DIR", local_data_dir / "uploads")).resolve()
    local_metadata_dir = Path(
        os.getenv("LOCAL_METADATA_DIR", local_data_dir / "metadata")
    ).resolve()
    local_chroma_dir = Path(os.getenv("LOCAL_CHROMA_DIR", local_data_dir / "chroma")).resolve()
    docling_artifacts_path = Path(
        os.getenv("DOCLING_ARTIFACTS_PATH", local_data_dir / "docling-models")
    ).resolve()

    environment = os.getenv("APP_ENV", "local").lower()
    vector_backend = os.getenv("VECTOR_BACKEND", "local" if environment == "local" else "firestore")
    metadata_backend = os.getenv(
        "METADATA_BACKEND", "local" if environment == "local" else "firestore"
    )
    storage_backend = os.getenv("STORAGE_BACKEND", "local" if environment == "local" else "gcs")

    return Settings(
        app_name="Ultra Doc-Intelligence",
        environment=environment,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        allowed_origins=_split_csv(
            os.getenv(
                "ALLOWED_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
            )
        ),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        google_cloud_project=os.getenv("GOOGLE_CLOUD_PROJECT"),
        gcs_bucket=os.getenv("GCS_BUCKET"),
        firestore_vector_collection=os.getenv("FIRESTORE_VECTOR_COLLECTION", "tms_chunks"),
        firestore_documents_collection=os.getenv(
            "FIRESTORE_DOCUMENTS_COLLECTION", "tms_documents"
        ),
        local_data_dir=local_data_dir,
        local_upload_dir=local_upload_dir,
        local_metadata_dir=local_metadata_dir,
        local_chroma_dir=local_chroma_dir,
        docling_artifacts_path=docling_artifacts_path,
        vector_backend=vector_backend,
        metadata_backend=metadata_backend,
        storage_backend=storage_backend,
        chunk_size=int(os.getenv("CHUNK_SIZE", "700")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        retrieval_k=int(os.getenv("RETRIEVAL_K", "8")),
        retrieval_fetch_k=int(os.getenv("RETRIEVAL_FETCH_K", "20")),
        rerank_top_n=int(os.getenv("RERANK_TOP_N", "5")),
        answer_confidence_threshold=float(os.getenv("ANSWER_CONFIDENCE_THRESHOLD", "0.60")),
        rerank_threshold=float(os.getenv("RERANK_THRESHOLD", "0.45")),
        use_docling=os.getenv("USE_DOCLING", "true").lower() == "true",
        gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004"),
        embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "768")),
    )


def ensure_local_directories(settings: Settings) -> None:
    settings.local_data_dir.mkdir(parents=True, exist_ok=True)
    settings.local_upload_dir.mkdir(parents=True, exist_ok=True)
    settings.local_metadata_dir.mkdir(parents=True, exist_ok=True)
    settings.local_chroma_dir.mkdir(parents=True, exist_ok=True)
    settings.docling_artifacts_path.mkdir(parents=True, exist_ok=True)
