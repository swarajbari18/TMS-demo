from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile
from google.cloud import storage

from app.config import Settings


@dataclass
class StoredUpload:
    document_id: str
    local_path: Path
    storage_path: str
    original_filename: str
    content_type: str | None


class StorageService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.bucket_name = settings.gcs_bucket
        self.gcs_client = (
            storage.Client(project=settings.google_cloud_project)
            if settings.storage_backend == "gcs"
            else None
        )

    async def save_upload(self, file: UploadFile) -> StoredUpload:
        document_id = str(uuid4())
        filename = file.filename or "uploaded_document"
        local_path = self.settings.local_upload_dir / f"{document_id}_{filename}"
        contents = await file.read()
        local_path.write_bytes(contents)

        storage_path = str(local_path)
        if self.gcs_client and self.bucket_name:
            blob_path = f"documents/{document_id}/{filename}"
            bucket = self.gcs_client.bucket(self.bucket_name)
            bucket.blob(blob_path).upload_from_string(
                contents, content_type=file.content_type or "application/octet-stream"
            )
            storage_path = f"gs://{self.bucket_name}/{blob_path}"

        return StoredUpload(
            document_id=document_id,
            local_path=local_path,
            storage_path=storage_path,
            original_filename=filename,
            content_type=file.content_type,
        )
