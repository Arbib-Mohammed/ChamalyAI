"""
RAG orchestration service — wires together RagRetriever and RagModelRunner.
Mirrors the pattern of GenerationService.
"""

import logging
import time

from app.core.config import Settings
from app.schemas.rag import RagQueryRequest, RagQueryResponse, RetrievedDoc
from app.services.rag_model_runner import RagModelRunner
from app.services.rag_retriever import RagRetriever

logger = logging.getLogger(__name__)


class RagService:
    def __init__(
        self,
        settings: Settings,
        retriever: RagRetriever,
        model_runner: RagModelRunner,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.model_runner = model_runner

    def query(self, request: RagQueryRequest) -> RagQueryResponse:
        """Full RAG pipeline: retrieve → generate → return answer + sources."""
        top_k = request.top_k or self.settings.rag_retrieval_top_k

        # 1. Retrieve
        articles = self.retriever.retrieve(request.query, top_k=top_k)
        logger.info(
            "RAG retrieved docs: %s",
            [
                {
                    "id": art.get("id"),
                    "article": art.get("article_number"),
                    "law": art.get("law_reference"),
                    "tag": art.get("thematic_tag"),
                    "distance": round(art["distance"], 4) if isinstance(art.get("distance"), float) else None,
                }
                for art in articles
            ],
        )

        # 2. Generate
        started = time.perf_counter()
        result = self.model_runner.generate(articles, request.query)
        elapsed = round(time.perf_counter() - started, 3)

        logger.info(
            "RAG query complete in %.2fs. docs=%d answer_len=%d",
            elapsed,
            len(articles),
            len(result.answer),
        )

        retrieved_docs = [
            RetrievedDoc(
                id=art["id"],
                text=art["text"],
                law_reference=art.get("law_reference", ""),
                article_number=art.get("article_number", ""),
                thematic_tag=art.get("thematic_tag", ""),
                distance=art.get("distance"),
            )
            for art in articles
        ]

        return RagQueryResponse(
            query=request.query,
            retrieved_docs=retrieved_docs,
            answer=result.answer,
            generation_seconds=elapsed,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )
