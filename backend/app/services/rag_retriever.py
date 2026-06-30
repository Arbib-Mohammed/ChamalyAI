"""
RAG retriever — ChromaDB + sentence-transformers.

Graph-augmented retrieval (Step A: cosine similarity top-k,
Step B/C: force-fetch linked child articles from metadata).

This module is GPU-environment-only; chromadb and sentence-transformers
must be installed from requirements-model.txt.
"""

import json
import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)


def _expand_query_for_retrieval(query: str) -> str:
    """Add legal synonyms for common consumer-return questions before embedding."""
    consumer_terms = [
        "رجع",
        "نرجع",
        "ترجع",
        "الإرجاع",
        "التراجع",
        "سروال",
        "سلعة",
        "شريتو",
        "لبستو",
        "اللون",
        "بدل",
        "تبديل",
    ]
    if any(term in query for term in consumer_terms):
        return (
            f"{query}\n"
            "حق التراجع حماية المستهلك إرجاع السلعة البيع عن بعد الضمان العيب الخفي تبديل السلعة"
        )
    return query


class RagRetriever:
    """Encapsulates the ChromaDB collection and the embedding model."""

    def __init__(self, embedding_model_id: str, collection_name: str, hf_token_env: str = "HF_TOKEN2") -> None:
        self.embedding_model_id = embedding_model_id
        self.collection_name = collection_name
        self.hf_token_env = hf_token_env

        self._embedding_model: Any | None = None
        self._collection: Any | None = None
        self._id_to_article: dict[str, dict] = {}
        self._doc_count: int = 0

    # ── Public interface ────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._collection is not None and self._doc_count > 0

    @property
    def doc_count(self) -> int:
        return self._doc_count

    def index(self, articles: list[dict]) -> int:
        """
        Encode and upsert a list of article dicts into ChromaDB.
        Each dict must have at minimum: 'id', 'text'.
        Optional keys: 'law_reference', 'article_number', 'thematic_tag', 'linked_child_ids'.

        Returns the number of indexed documents.
        """
        self._ensure_embedding_model()

        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "chromadb is not installed. Add it to requirements-model.txt and install in the GPU environment."
            ) from exc

        # Build id→article map for graph-augmented retrieval
        self._id_to_article = {item["id"]: item for item in articles}

        # (Re-)create ChromaDB in-memory collection
        client = chromadb.Client()
        try:
            client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info("Generating embeddings for %d articles…", len(articles))
        texts = [item["text"] for item in articles]
        doc_ids = [item["id"] for item in articles]

        embeddings = self._embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        metadatas = [
            {
                "law_reference": item.get("law_reference", ""),
                "article_number": item.get("article_number", ""),
                "thematic_tag": item.get("thematic_tag", ""),
                "linked_child_ids": json.dumps(item.get("linked_child_ids", []), ensure_ascii=False),
            }
            for item in articles
        ]

        self._collection.upsert(
            ids=doc_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        self._doc_count = self._collection.count()
        logger.info("ChromaDB collection '%s' ready: %d documents.", self.collection_name, self._doc_count)
        return self._doc_count

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        """
        Graph-augmented retrieval:
          Step A — ChromaDB cosine similarity top-k
          Step B/C — force-fetch linked child articles from metadata

        Returns a list of article dicts with an extra 'distance' key.
        """
        if not self.is_ready:
            raise RuntimeError("Retriever is not ready. Call /api/rag/index first.")

        self._ensure_embedding_model()

        retrieval_query = _expand_query_for_retrieval(query)
        if retrieval_query != query:
            logger.info("Expanded RAG retrieval query with consumer-return legal terms.")

        q_emb = self._embedding_model.encode([retrieval_query], normalize_embeddings=True).tolist()

        results = self._collection.query(
            query_embeddings=q_emb,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        retrieved_articles: list[dict] = []
        retrieved_ids: set[str] = set()

        for rank, doc_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][rank]
            text = results["documents"][0][rank]
            distance = results["distances"][0][rank]

            article = {
                "id": doc_id,
                "text": text,
                "law_reference": meta.get("law_reference", ""),
                "article_number": meta.get("article_number", ""),
                "thematic_tag": meta.get("thematic_tag", ""),
                "linked_child_ids": json.loads(meta.get("linked_child_ids", "[]")),
                "distance": float(distance),
            }
            retrieved_articles.append(article)
            retrieved_ids.add(doc_id)

        # Step B/C — resolve linked children
        for article in list(retrieved_articles):
            for child_id in article.get("linked_child_ids", []):
                if child_id not in retrieved_ids and child_id in self._id_to_article:
                    child = dict(self._id_to_article[child_id])
                    child.setdefault("distance", None)
                    retrieved_articles.append(child)
                    retrieved_ids.add(child_id)
                    logger.debug("Graph-augmented: appended child %s (parent %s)", child_id, article["id"])

        return retrieved_articles

    # ── Private helpers ─────────────────────────────────────────────────────

    def _ensure_embedding_model(self) -> None:
        if self._embedding_model is not None:
            return

        try:
            from huggingface_hub import login
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Add it to requirements-model.txt and install in the GPU environment."
            ) from exc

        logger.info("Loading embedding model: %s", self.embedding_model_id)
        hf_token = os.environ.get(self.hf_token_env)
        if hf_token:
            login(token=hf_token)
            logger.info("Hugging Face login succeeded before loading embedding model.")

        try:
            self._embedding_model = SentenceTransformer(self.embedding_model_id, token=hf_token)
        except TypeError:
            self._embedding_model = SentenceTransformer(self.embedding_model_id)

        logger.info(
            "Embedding model loaded. dim=%d",
            self._embedding_model.get_sentence_embedding_dimension(),
        )
