from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.config import Settings


class LLMService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._embeddings: GoogleGenerativeAIEmbeddings | None = None
        self._chat_model: ChatGoogleGenerativeAI | None = None

    @property
    def embeddings(self) -> GoogleGenerativeAIEmbeddings:
        if self._embeddings is None:
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model=self.settings.gemini_embedding_model,
                output_dimensionality=self.settings.embedding_dimensions,
                google_api_key=self.settings.google_api_key,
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
