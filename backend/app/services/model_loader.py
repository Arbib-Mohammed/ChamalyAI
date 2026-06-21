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
        logger.info(
            "Loading model_id=%s subfolder=%s with Unsloth",
            self.settings.model_id,
            self.settings.model_subfolder,
        )

        try:
            from huggingface_hub import login
            import torch
            from unsloth import FastModel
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

        model_name_or_path = self._resolve_model_path(hf_token)
        model, tokenizer = FastModel.from_pretrained(
            model_name=model_name_or_path,
            max_seq_length=self.settings.max_seq_length,
            load_in_4bit=self.settings.load_in_4bit,
            dtype=None,
            token=hf_token,
        )
        FastModel.for_inference(model)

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

    def _resolve_model_path(self, hf_token: str | None) -> str:
        if not self.settings.model_subfolder:
            return self.settings.model_id

        from huggingface_hub import snapshot_download

        logger.info(
            "Resolving model subfolder repo_id=%s subfolder=%s",
            self.settings.model_id,
            self.settings.model_subfolder,
        )
        repo_path = snapshot_download(
            repo_id=self.settings.model_id,
            token=hf_token,
        )
        return os.path.join(repo_path, self.settings.model_subfolder)

    def generate(
        self,
        messages: list[dict[str, str]],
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

        prompt_text = self._build_prompt_text(messages)
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.settings.max_seq_length,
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

        generation_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": settings.max_new_tokens,
            "min_new_tokens": settings.min_new_tokens,
            "do_sample": settings.do_sample,
            "repetition_penalty": settings.repetition_penalty,
            "no_repeat_ngram_size": 3,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "stopping_criteria": stopping_criteria,
        }
        if settings.do_sample:
            generation_kwargs["temperature"] = settings.temperature
            generation_kwargs["top_p"] = settings.top_p

        with torch.inference_mode():
            output_ids = self.model.generate(**generation_kwargs)

        completion_ids = output_ids[0][prompt_tokens:]
        raw_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        text = self._clean_response(raw_text)
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(completion_ids.shape[-1]),
            cancelled=bool(cancel_event and cancel_event.is_set()),
        )

    def _build_prompt_text(self, messages: list[dict[str, str]]) -> str:
        try:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if text:
                return str(text)
        except Exception:
            logger.exception("Tokenizer chat template failed. Falling back to manual prompt format.")

        parts: list[str] = []
        for item in messages:
            role = item["role"]
            content = item["content"]
            if role == "system":
                parts.append(content)
            elif role == "user":
                parts.append(f"المستخدم: {content}")
            elif role == "assistant":
                parts.append(f"المساعد: {content}")

        parts.append("المساعد:")
        return "\n\n".join(parts)

    def status_details(self) -> dict[str, str | int | float | bool | None]:
        return {
            "max_seq_length": self.settings.max_seq_length,
            "load_in_4bit": self.settings.load_in_4bit,
            "model_subfolder": self.settings.model_subfolder,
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

    @property
    def model_id(self) -> str:
        return self.runner.settings.model_id

    @property
    def model_subfolder(self) -> str | None:
        return self.runner.settings.model_subfolder

    def load(self, model_id: str | None = None, model_subfolder: str | None = None) -> float:
        with self._lock:
            requested_settings = self._settings_for_request(model_id, model_subfolder)
            if self._requires_new_runner(requested_settings):
                logger.info(
                    "Switching model target from %s subfolder=%s to %s subfolder=%s",
                    self.runner.settings.model_id,
                    self.runner.settings.model_subfolder,
                    requested_settings.model_id,
                    requested_settings.model_subfolder,
                )
                self._release_runner()
                self.runner = self._create_runner(requested_settings)
            return self.runner.load()

    def _release_runner(self) -> None:
        try:
            import gc
            import torch

            self.runner.model = None
            self.runner.tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.exception("Failed to release previous model runner cleanly.")

    def _settings_for_request(self, model_id: str | None, model_subfolder: str | None) -> Settings:
        updates: dict[str, str | None] = {}
        if model_id is not None:
            updates["model_id"] = model_id
        if model_subfolder is not None:
            updates["model_subfolder"] = model_subfolder or None
        return self.settings.model_copy(update=updates) if updates else self.settings

    def _requires_new_runner(self, requested_settings: Settings) -> bool:
        return (
            self.runner.settings.model_id != requested_settings.model_id
            or self.runner.settings.model_subfolder != requested_settings.model_subfolder
        )

    def generate(
        self,
        messages: list[dict[str, str]],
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
