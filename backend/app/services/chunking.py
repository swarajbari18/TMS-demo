from __future__ import annotations

import re
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.models.schemas import ChunkRecord


def _clean_text(text: str) -> str:
    return re.sub(r"\s+\n", "\n", re.sub(r"\n{3,}", "\n\n", text)).strip()


def _guess_section_title(document: Document) -> str | None:
    for key in ("h3", "h2", "h1", "Header_3", "Header_2", "Header_1"):
        if document.metadata.get(key):
            return str(document.metadata[key])
    return None


def _extract_page(metadata: dict) -> int | None:
    for key in ("page", "page_number"):
        if metadata.get(key) is not None:
            try:
                return int(metadata[key]) + (0 if key == "page_number" else 1)
            except (TypeError, ValueError):
                return None
    return None


class ChunkingService:
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self.chunk_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
            ],
            strip_headers=False,
        )

    def chunk_documents(
        self,
        documents: list[Document],
        document_id: str,
        document_type: str,
        parse_strategy: str,
    ) -> list[ChunkRecord]:
        section_docs = self._split_structured_documents(documents, parse_strategy)
        text_chunks = self._build_text_chunks(section_docs, document_id, document_type)
        field_chunks = self._build_field_chunks(documents, document_id, document_type, len(text_chunks))
        table_chunks = self._build_table_chunks(documents, document_id, document_type, len(text_chunks) + len(field_chunks))
        page_summaries = self._build_page_summary_chunks(
            documents,
            document_id,
            document_type,
            len(text_chunks) + len(field_chunks) + len(table_chunks),
        )

        all_chunks = text_chunks + field_chunks + table_chunks + page_summaries
        return [
            chunk.model_copy(update={"chunk_index": index})
            for index, chunk in enumerate(all_chunks)
        ]

    def _split_structured_documents(
        self, documents: list[Document], parse_strategy: str
    ) -> list[Document]:
        if parse_strategy.startswith("docling"):
            section_docs: list[Document] = []
            for doc in documents:
                if "#" in doc.page_content:
                    section_docs.extend(self.markdown_splitter.split_text(doc.page_content))
                else:
                    section_docs.append(doc)
            return section_docs
        return documents

    def _build_text_chunks(
        self, documents: list[Document], document_id: str, document_type: str
    ) -> list[ChunkRecord]:
        chunks = self.chunk_splitter.split_documents(documents)
        records: list[ChunkRecord] = []
        for index, chunk in enumerate(chunks):
            clean_text = _clean_text(chunk.page_content)
            if not clean_text:
                continue
            page = _extract_page(chunk.metadata)
            section_title = _guess_section_title(chunk)
            records.append(
                ChunkRecord(
                    chunk_id=f"{document_id}-text-{index}",
                    document_id=document_id,
                    chunk_index=index,
                    chunk_type="text",
                    text=clean_text,
                    search_text=self._build_search_text(
                        clean_text, document_type=document_type, page=page, section_title=section_title
                    ),
                    page=page,
                    section_title=section_title,
                    metadata={"source": chunk.metadata.get("source")},
                )
            )
        return records

    def _build_field_chunks(
        self, documents: Iterable[Document], document_id: str, document_type: str, offset: int
    ) -> list[ChunkRecord]:
        records: list[ChunkRecord] = []
        field_index = 0
        for doc in documents:
            page = _extract_page(doc.metadata)
            for line in doc.page_content.splitlines():
                normalized = _clean_text(line)
                if not normalized or ":" not in normalized:
                    continue
                label, value = normalized.split(":", 1)
                if len(label.split()) > 8 or len(value.strip()) < 2:
                    continue
                field_name = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:80] or None
                records.append(
                    ChunkRecord(
                        chunk_id=f"{document_id}-field-{field_index}",
                        document_id=document_id,
                        chunk_index=offset + field_index,
                        chunk_type="field",
                        text=normalized,
                        search_text=self._build_search_text(
                            normalized,
                            document_type=document_type,
                            page=page,
                            section_title="field",
                        ),
                        page=page,
                        section_title="field",
                        field_name=field_name,
                        metadata={"source": doc.metadata.get("source")},
                    )
                )
                field_index += 1
        return records

    def _build_table_chunks(
        self, documents: Iterable[Document], document_id: str, document_type: str, offset: int
    ) -> list[ChunkRecord]:
        records: list[ChunkRecord] = []
        table_index = 0
        for doc in documents:
            page = _extract_page(doc.metadata)
            for line in doc.page_content.splitlines():
                normalized = _clean_text(line)
                if not normalized:
                    continue
                if "|" not in normalized and len(re.findall(r"\s{2,}", line)) == 0:
                    continue
                if len(normalized.split()) < 3:
                    continue
                records.append(
                    ChunkRecord(
                        chunk_id=f"{document_id}-table-{table_index}",
                        document_id=document_id,
                        chunk_index=offset + table_index,
                        chunk_type="table",
                        text=normalized,
                        search_text=self._build_search_text(
                            normalized,
                            document_type=document_type,
                            page=page,
                            section_title="table",
                        ),
                        page=page,
                        section_title="table",
                        metadata={"source": doc.metadata.get("source")},
                    )
                )
                table_index += 1
        return records

    def _build_page_summary_chunks(
        self, documents: Iterable[Document], document_id: str, document_type: str, offset: int
    ) -> list[ChunkRecord]:
        grouped_pages: dict[int | None, list[str]] = {}
        for doc in documents:
            page = _extract_page(doc.metadata)
            grouped_pages.setdefault(page, [])
            lines = [
                _clean_text(line)
                for line in doc.page_content.splitlines()
                if len(_clean_text(line)) > 3
            ]
            grouped_pages[page].extend(lines[:6])

        records: list[ChunkRecord] = []
        for index, (page, lines) in enumerate(grouped_pages.items()):
            if not lines:
                continue
            summary_text = "\n".join(dict.fromkeys(lines))[:1200]
            records.append(
                ChunkRecord(
                    chunk_id=f"{document_id}-summary-{index}",
                    document_id=document_id,
                    chunk_index=offset + index,
                    chunk_type="page_summary",
                    text=summary_text,
                    search_text=self._build_search_text(
                        summary_text,
                        document_type=document_type,
                        page=page,
                        section_title="page summary",
                    ),
                    page=page,
                    section_title="page summary",
                    metadata={},
                )
            )
        return records

    @staticmethod
    def _build_search_text(
        text: str, document_type: str, page: int | None, section_title: str | None
    ) -> str:
        context_parts = [f"Document type: {document_type}"]
        if page is not None:
            context_parts.append(f"Page: {page}")
        if section_title:
            context_parts.append(f"Section: {section_title}")
        context_parts.append(f"Content: {text}")
        return "\n".join(context_parts)
