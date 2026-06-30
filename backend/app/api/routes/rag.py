"""
RAG API routes — status, load model, index documents, query.
Follows the same pattern as model.py and chat.py.
"""

import json
import logging
import os

from fastapi import APIRouter, HTTPException, status

from app.core.config import SettingsDep
from app.schemas.rag import (
    RagIndexResponse,
    RagLoadResponse,
    RagQueryRequest,
    RagQueryResponse,
    RagStatusResponse,
)
from app.services.dependencies import RagModelRunnerDep, RagRetrieverDep, RagServiceDep

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/rag", tags=["rag"])


def _commit_modal_cache_if_available() -> None:
    """Persist Hugging Face cache writes when running inside Modal."""
    if os.environ.get("APP_ENV") != "modal":
        return

    volume_name = os.environ.get("MODAL_CACHE_VOLUME_NAME")
    if not volume_name:
        return

    try:
        import modal

        modal.Volume.from_name(volume_name).commit()
        logger.info("Modal cache volume '%s' committed.", volume_name)
    except Exception:
        logger.warning("Could not explicitly commit Modal cache volume '%s'.", volume_name, exc_info=True)


@router.get("/status", response_model=RagStatusResponse)
def rag_status(
    settings: SettingsDep,
    retriever: RagRetrieverDep,
    model_runner: RagModelRunnerDep,
) -> RagStatusResponse:
    return RagStatusResponse(
        retriever_ready=retriever.is_ready,
        model_ready=model_runner.is_ready,
        doc_count=retriever.doc_count,
        collection_name=settings.rag_collection_name,
        embedding_model=settings.rag_embedding_model,
        rag_base_model=settings.rag_base_model_id,
    )


@router.post("/load", response_model=RagLoadResponse)
def rag_load_model(model_runner: RagModelRunnerDep) -> RagLoadResponse:
    """Load the RAG base model + RAFT LoRA adapter into GPU memory."""
    try:
        load_seconds = model_runner.load()
    except RuntimeError as exc:
        logger.exception("RAG model load failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    _commit_modal_cache_if_available()

    return RagLoadResponse(
        model_ready=model_runner.is_ready,
        rag_base_model=model_runner.settings.rag_base_model_id,
        message="RAG model loaded successfully." if model_runner.is_ready else "Load failed.",
        load_seconds=round(load_seconds, 3),
    )


@router.post("/index", response_model=RagIndexResponse)
def rag_index(
    settings: SettingsDep,
    retriever: RagRetrieverDep,
) -> RagIndexResponse:
    """
    Read the JSON data file configured via RAG_DATA_PATH and index it into ChromaDB.
    The file must be a JSON array of article objects, each with at minimum: 'id', 'text'.
    """
    import time

    if not settings.rag_data_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "RAG_DATA_PATH is not configured. "
                "Set it in the .env file or environment to point to your JSON data file."
            ),
        )

    try:
        with open(settings.rag_data_path, encoding="utf-8") as f:
            articles: list[dict] = json.load(f)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Data file not found: {settings.rag_data_path}",
        ) from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid JSON in data file: {exc}",
        ) from exc

    if not isinstance(articles, list) or not articles:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Data file must be a non-empty JSON array of article objects.",
        )

    try:
        started = time.perf_counter()
        count = retriever.index(articles)
        elapsed = round(time.perf_counter() - started, 3)
    except RuntimeError as exc:
        logger.exception("RAG indexing failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return RagIndexResponse(
        indexed=count,
        collection_name=settings.rag_collection_name,
        index_seconds=elapsed,
    )


@router.post("/query", response_model=RagQueryResponse)
def rag_query(
    request: RagQueryRequest,
    rag_service: RagServiceDep,
) -> RagQueryResponse:
    """Full RAG pipeline: retrieve relevant documents then generate an answer."""
    if not rag_service.retriever.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG index is not ready. Call POST /api/rag/index first.",
        )
    if not rag_service.model_runner.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG model is not loaded. Call POST /api/rag/load first.",
        )

    try:
        return rag_service.query(request)
    except RuntimeError as exc:
        logger.exception("RAG query failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
