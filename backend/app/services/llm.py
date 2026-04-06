from __future__ import annotations

from google import genai
from google.genai import types
from langchain_core.embeddings import Embeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.config import Settings


class DirectGeminiEmbeddings(Embeddings):
    def __init__(self, model: str, google_api_key: str | None, output_dimensionality: int) -> None:
        self.model = model
        self.output_dimensionality = output_dimensionality
        self.client = genai.Client(api_key=google_api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.models.embed_content(
            model=self.model,
            contents=texts,
            config=types.EmbedContentConfig(
                output_dimensionality=self.output_dimensionality,
                task_type="RETRIEVAL_DOCUMENT",
            ),
        )
        return [list(embedding.values) for embedding in response.embeddings]

    def embed_query(self, text: str) -> list[float]:
        response = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(
                output_dimensionality=self.output_dimensionality,
                task_type="RETRIEVAL_QUERY",
            ),
        )
        return list(response.embeddings[0].values)


class LLMService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._embeddings: Embeddings | None = None
        self._chat_model: ChatGoogleGenerativeAI | None = None

    @property
    def embeddings(self) -> Embeddings:
        if self._embeddings is None:
            self._embeddings = DirectGeminiEmbeddings(
                model=self.settings.gemini_embedding_model,
                google_api_key=self.settings.google_api_key,
                output_dimensionality=self.settings.embedding_dimensions,
            )
        return self._embeddings

    @property
    def chat_model(self) -> ChatGoogleGenerativeAI:
        if self._chat_model is None:
            self._chat_model = ChatGoogleGenerativeAI(
                model=self.settings.gemini_chat_model,
                google_api_key=self.settings.google_api_key,
                temperature=0.1,
            )
        return self._chat_model
