import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings
from app.schemas.chat import GenerationSettings

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    cancelled: bool = False


class ModelNotLoadedError(RuntimeError):
    pass


class UnsupportedModelBackendError(RuntimeError):
    pass


class CancellationRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, threading.Event] = {}

    def start(self, request_id: str | None) -> threading.Event | None:
        if not request_id:
            return None

        event = threading.Event()
        with self._lock:
            self._events[request_id] = event
        return event

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            event = self._events.get(request_id)
        if event is None:
            return False

        event.set()
        return True

    def finish(self, request_id: str | None) -> None:
        if not request_id:
            return

        with self._lock:
            self._events.pop(request_id, None)


class UnslothModelRunner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self.loaded_at: float | None = None
        self.load_seconds: float | None = None
        self.device_name: str | None = None
        self.vram_gb: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self) -> float:
        if self.is_loaded:
            return self.load_seconds or 0.0

        started = time.perf_counter()
        logger.info("Loading model_id=%s with Unsloth", self.settings.model_id)

        try:
            import torch
            from huggingface_hub import login
            from unsloth import FastLanguageModel
        except ImportError as exc:
            raise RuntimeError(
                "Missing model dependencies. Install backend/requirements-model.txt in the GPU environment."
            ) from exc

        hf_token = os.environ.get(self.settings.hf_token_env)
        if hf_token:
            login(token=hf_token)
            logger.info("Hugging Face login succeeded using env var %s", self.settings.hf_token_env)
        else:
            logger.warning(
                "Hugging Face token env var %s is not set. Public models may still load.",
                self.settings.hf_token_env,
            )

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.settings.model_id,
            max_seq_length=self.settings.max_seq_length,
            load_in_4bit=self.settings.load_in_4bit,
            dtype=None,
            token=hf_token,
        )
        FastLanguageModel.for_inference(model)

        tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        self.model = model
        self.tokenizer = tokenizer
        self.loaded_at = time.time()
        self.load_seconds = time.perf_counter() - started

        if torch.cuda.is_available():
            self.device_name = torch.cuda.get_device_name(0)
            self.vram_gb = round(torch.cuda.memory_allocated() / 1024**3, 2)

        logger.info(
            "Model loaded in %.2fs. device=%s vram_gb=%s",
            self.load_seconds,
            self.device_name or "unknown",
            self.vram_gb,
        )
        return self.load_seconds

    def generate(
        self,
        messages: list[dict[str, object]],
        settings: GenerationSettings,
        cancel_event: threading.Event | None = None,
    ) -> GenerationResult:
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded. Call POST /api/model/load first.")

        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class CancellationStoppingCriteria(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                return bool(cancel_event and cancel_event.is_set())

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.model.device)
        elif hasattr(self.model, "device"):
            inputs = {key: value.to(self.model.device) for key, value in inputs.items()}

        prompt_tokens = int(inputs["input_ids"].shape[-1])
        logger.info(
            "Generating response prompt_tokens=%s max_new_tokens=%s temperature=%s top_p=%s",
            prompt_tokens,
            settings.max_new_tokens,
            settings.temperature,
            settings.top_p,
        )

        stopping_criteria = StoppingCriteriaList()
        if cancel_event is not None:
            stopping_criteria.append(CancellationStoppingCriteria())

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=settings.max_new_tokens,
                min_new_tokens=settings.min_new_tokens,
                temperature=settings.temperature,
                top_p=settings.top_p,
                top_k=settings.top_k,
                repetition_penalty=settings.repetition_penalty,
                do_sample=settings.do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                stopping_criteria=stopping_criteria,
            )

        completion_ids = output_ids[0][prompt_tokens:]
        raw_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        text = self._clean_response(raw_text)
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(completion_ids.shape[-1]),
            cancelled=bool(cancel_event and cancel_event.is_set()),
        )

    def status_details(self) -> dict[str, str | int | float | bool | None]:
        return {
            "max_seq_length": self.settings.max_seq_length,
            "load_in_4bit": self.settings.load_in_4bit,
            "loaded_at": self.loaded_at,
            "load_seconds": self.load_seconds,
            "device_name": self.device_name,
            "vram_gb": self.vram_gb,
            "hf_token_env": self.settings.hf_token_env,
        }

    def _clean_response(self, text: str | None) -> str:
        if not text:
            return ""

        cleaned = str(text).strip()
        remove_tokens = [
            "<bos>",
            "<eos>",
            "<start_of_turn>",
            "<end_of_turn>",
            "<turn|>",
            "<|turn>",
            "model\n",
            "assistant\n",
            "user\n",
            "Assistant:",
            "User:",
            "المستخدم:",
            "المساعد:",
        ]
        for token in remove_tokens:
            cleaned = cleaned.replace(token, "")

        stop_markers = [
            "\nUser:",
            "\nAssistant:",
            "\nالمستخدم:",
            "\nالمساعد:",
            "<start_of_turn>",
            "<end_of_turn>",
            "<turn|>",
            "<|turn>",
        ]
        for marker in stop_markers:
            if marker in cleaned:
                cleaned = cleaned.split(marker)[0].strip()

        cleaned = re.sub(r"(?:<\|?turn\|?>)+", "", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        return cleaned.strip()


class ModelManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._cancellations = CancellationRegistry()
        self.runner = self._create_runner(settings)

    def _create_runner(self, settings: Settings) -> UnslothModelRunner:
        if settings.model_backend != "unsloth":
            raise UnsupportedModelBackendError(f"Unsupported MODEL_BACKEND={settings.model_backend}")
        return UnslothModelRunner(settings)

    @property
    def is_loaded(self) -> bool:
        return self.runner.is_loaded

    def load(self) -> float:
        with self._lock:
            return self.runner.load()

    def generate(
        self,
        messages: list[dict[str, object]],
        settings: GenerationSettings,
        request_id: str | None = None,
    ) -> GenerationResult:
        cancel_event = self._cancellations.start(request_id)
        with self._lock:
            try:
                return self.runner.generate(messages, settings, cancel_event)
            finally:
                self._cancellations.finish(request_id)

    def cancel(self, request_id: str) -> bool:
        return self._cancellations.cancel(request_id)

    def status_details(self) -> dict[str, str | int | float | bool | None]:
        return self.runner.status_details()
