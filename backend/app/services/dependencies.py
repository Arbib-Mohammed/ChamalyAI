from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from app.core.config import get_settings
from app.services.generation_service import GenerationService
from app.services.model_loader import ModelManager
from app.services.prompt_builder import PromptBuilder
from app.services.rag_model_runner import RagModelRunner
from app.services.rag_retriever import RagRetriever
from app.services.rag_service import RagService


@lru_cache
def get_model_manager() -> ModelManager:
    return ModelManager(get_settings())


@lru_cache
def get_prompt_builder() -> PromptBuilder:
    return PromptBuilder()


@lru_cache
def get_generation_service() -> GenerationService:
    return GenerationService(
        settings=get_settings(),
        model_manager=get_model_manager(),
        prompt_builder=get_prompt_builder(),
    )


@lru_cache
def get_rag_retriever() -> RagRetriever:
    settings = get_settings()
    return RagRetriever(
        embedding_model_id=settings.rag_embedding_model,
        collection_name=settings.rag_collection_name,
        hf_token_env=settings.hf_token_env,
    )


@lru_cache
def get_rag_model_runner() -> RagModelRunner:
    return RagModelRunner(get_settings())


@lru_cache
def get_rag_service() -> RagService:
    return RagService(
        settings=get_settings(),
        retriever=get_rag_retriever(),
        model_runner=get_rag_model_runner(),
    )


ModelManagerDep = Annotated[ModelManager, Depends(get_model_manager)]
GenerationServiceDep = Annotated[GenerationService, Depends(get_generation_service)]
RagRetrieverDep = Annotated[RagRetriever, Depends(get_rag_retriever)]
RagModelRunnerDep = Annotated[RagModelRunner, Depends(get_rag_model_runner)]
RagServiceDep = Annotated[RagService, Depends(get_rag_service)]

