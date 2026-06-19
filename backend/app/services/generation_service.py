import logging
import time

from app.core.config import Settings
from app.schemas.chat import ChatRequest, ChatResponse, GenerationSettings
from app.services.model_loader import ModelManager
from app.services.prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class GenerationService:
    def __init__(
        self,
        settings: Settings,
        model_manager: ModelManager,
        prompt_builder: PromptBuilder,
    ) -> None:
        self.settings = settings
        self.model_manager = model_manager
        self.prompt_builder = prompt_builder

    def generate_chat_response(self, request: ChatRequest) -> ChatResponse:
        generation_settings = request.generation or self.default_generation_settings()
        messages = self.prompt_builder.build_messages(
            message=request.message,
            history=request.history,
            system_prompt=request.system_prompt,
        )
        prompt_text = self.prompt_builder.build_text(
            tokenizer=self.model_manager.runner.tokenizer,
            messages=messages,
        )

        started = time.perf_counter()
        result = self.model_manager.generate(prompt_text, generation_settings, request.request_id)
        elapsed = time.perf_counter() - started
        logger.info("Generated response in %.2fs cancelled=%s", elapsed, result.cancelled)

        return ChatResponse(
            answer=result.text,
            model_id=self.settings.model_id,
            generation_seconds=round(elapsed, 3),
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            cancelled=result.cancelled,
        )

    def default_generation_settings(self) -> GenerationSettings:
        return GenerationSettings(
            temperature=self.settings.default_temperature,
            top_p=self.settings.default_top_p,
            top_k=self.settings.default_top_k,
            max_new_tokens=self.settings.default_max_new_tokens,
            min_new_tokens=self.settings.default_min_new_tokens,
            repetition_penalty=self.settings.default_repetition_penalty,
        )
