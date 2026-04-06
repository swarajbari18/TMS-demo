from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class LoadedDocumentBundle:
    documents: list[Document]
    strategy: str


class DocumentLoaderService:
    def __init__(self, settings: Settings, use_docling: bool = True) -> None:
        self.settings = settings
        self.use_docling = use_docling

    def load(self, file_path: Path) -> LoadedDocumentBundle:
        extension = file_path.suffix.lower()
        if extension == ".pdf":
            return self._load_pdf(file_path)
        if extension == ".docx":
            return self._load_docx(file_path)
        if extension == ".txt":
            return self._load_txt(file_path)
        raise ValueError(f"Unsupported file type: {extension}")

    def _load_pdf(self, file_path: Path) -> LoadedDocumentBundle:
        if self.use_docling:
            try:
                from langchain_docling.loader import DoclingLoader, ExportType
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import (
                    PdfPipelineOptions,
                    TesseractCliOcrOptions,
                )
                from docling.document_converter import DocumentConverter, PdfFormatOption

                pipeline_options = PdfPipelineOptions(
                    artifacts_path=str(self.settings.docling_artifacts_path)
                )
                pipeline_options.do_ocr = True
                pipeline_options.ocr_options = TesseractCliOcrOptions()
                converter = DocumentConverter(
                    format_options={
                        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
                    }
                )

                loader = DoclingLoader(
                    file_path=str(file_path),
                    export_type=ExportType.MARKDOWN,
                    converter=converter,
                )
                return LoadedDocumentBundle(documents=loader.load(), strategy="docling_markdown")
            except Exception as exc:
                logger.warning("Docling PDF load failed, falling back to PyPDFLoader: %s", exc)

        from langchain_community.document_loaders import PyPDFLoader

        loader = PyPDFLoader(str(file_path), mode="page")
        return LoadedDocumentBundle(documents=loader.load(), strategy="pypdf_page")

    def _load_docx(self, file_path: Path) -> LoadedDocumentBundle:
        if self.use_docling:
            try:
                from langchain_docling.loader import DoclingLoader, ExportType
                from docling.document_converter import DocumentConverter

                converter = DocumentConverter()
                loader = DoclingLoader(
                    file_path=str(file_path),
                    export_type=ExportType.MARKDOWN,
                    converter=converter,
                )
                return LoadedDocumentBundle(documents=loader.load(), strategy="docling_markdown")
            except Exception as exc:
                logger.warning("Docling DOCX load failed, falling back to Docx2txtLoader: %s", exc)

        from langchain_community.document_loaders import Docx2txtLoader

        loader = Docx2txtLoader(str(file_path))
        return LoadedDocumentBundle(documents=loader.load(), strategy="docx2txt")

    def _load_txt(self, file_path: Path) -> LoadedDocumentBundle:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        return LoadedDocumentBundle(
            documents=[Document(page_content=text, metadata={"source": str(file_path)})],
            strategy="plain_text",
        )
