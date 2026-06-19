from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from app.core.config import get_settings
from app.services.generation_service import GenerationService
from app.services.model_loader import ModelManager
from app.services.prompt_builder import PromptBuilder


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


ModelManagerDep = Annotated[ModelManager, Depends(get_model_manager)]
GenerationServiceDep = Annotated[GenerationService, Depends(get_generation_service)]
