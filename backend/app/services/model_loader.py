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

BASE_ADAPTER_KEY = "base"


@dataclass(frozen=True)
class AdapterSpec:
    key: str
    label: str
    repo_id: str | None = None
    subfolder: str | None = None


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
        self.loaded_adapters: set[str] = set()
        self.active_adapter_key: str = BASE_ADAPTER_KEY
        self.active_adapter_label: str = "Base model"
        self._adapter_specs = self._build_adapter_specs(settings)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    @property
    def base_model_id(self) -> str:
        return self.settings.base_model_id

    def load(self, adapter_key: str | None = None) -> float:
        requested_key = adapter_key or BASE_ADAPTER_KEY
        if requested_key not in self._adapter_specs:
            supported = ", ".join(self._adapter_specs)
            raise ValueError(f"Unknown adapter_key={requested_key}. Supported values: {supported}")

        started = time.perf_counter()
        if not self.is_loaded:
            self._load_base_model()

        self._activate_adapter(requested_key)
        elapsed = time.perf_counter() - started
        logger.info(
            "Model target ready in %.2fs. base=%s active_adapter=%s",
            elapsed,
            self.settings.base_model_id,
            self.active_adapter_key,
        )
        return elapsed

    def _load_base_model(self) -> None:
        started = time.perf_counter()
        logger.info("Loading base model_id=%s with Unsloth", self.settings.base_model_id)

        try:
            from huggingface_hub import login
            import torch
            from unsloth import FastLanguageModel
        except ImportError as exc:
            raise RuntimeError(
                "Missing model dependencies. Install backend/requirements-model.txt in the GPU environment."
            ) from exc

        hf_token = self._hf_token()
        if hf_token:
            login(token=hf_token)
            logger.info("Hugging Face login succeeded using env var %s", self.settings.hf_token_env)
        else:
            logger.warning(
                "Hugging Face token env var %s is not set. Public models may still load.",
                self.settings.hf_token_env,
            )

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.settings.base_model_id,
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
            "Base model loaded in %.2fs. device=%s vram_gb=%s",
            self.load_seconds,
            self.device_name or "unknown",
            self.vram_gb,
        )

    def _activate_adapter(self, adapter_key: str) -> None:
        spec = self._adapter_specs[adapter_key]
        if adapter_key == BASE_ADAPTER_KEY:
            self._disable_adapter_layers()
            self.active_adapter_key = spec.key
            self.active_adapter_label = spec.label
            return

        if adapter_key not in self.loaded_adapters:
            self._load_adapter(spec)

        self._enable_adapter_layers()
        self.model.set_adapter(adapter_key)
        self.active_adapter_key = spec.key
        self.active_adapter_label = spec.label
        logger.info("Activated adapter key=%s label=%s", spec.key, spec.label)

    def _load_adapter(self, spec: AdapterSpec) -> None:
        if self.model is None:
            raise ModelNotLoadedError("Base model must be loaded before loading adapters.")
        if spec.repo_id is None:
            raise ValueError(f"Adapter {spec.key} has no repo_id configured.")

        try:
            from peft import PeftModel
            from unsloth import FastLanguageModel
        except ImportError as exc:
            raise RuntimeError("Missing PEFT/Unsloth dependencies for adapter loading.") from exc

        adapter_path = self._resolve_adapter_path(spec)
        logger.info("Loading adapter key=%s label=%s path=%s", spec.key, spec.label, adapter_path)

        if not self.loaded_adapters:
            self.model = PeftModel.from_pretrained(
                self.model,
                adapter_path,
                adapter_name=spec.key,
                token=self._hf_token(),
            )
        else:
            self.model.load_adapter(
                adapter_path,
                adapter_name=spec.key,
                token=self._hf_token(),
            )

        self.loaded_adapters.add(spec.key)
        FastLanguageModel.for_inference(self.model)

    def _resolve_adapter_path(self, spec: AdapterSpec) -> str:
        if not spec.subfolder:
            return spec.repo_id or ""

        from huggingface_hub import snapshot_download

        repo_path = snapshot_download(
            repo_id=spec.repo_id,
            repo_type="model",
            allow_patterns=[f"{spec.subfolder}/*"],
            token=self._hf_token(),
        )
        return os.path.join(repo_path, spec.subfolder)

    def _disable_adapter_layers(self) -> None:
        if self.model is None:
            return
        for target in (self.model, getattr(self.model, "base_model", None)):
            disable = getattr(target, "disable_adapter_layers", None)
            if callable(disable):
                disable()
                logger.info("Adapter layers disabled; using base model only.")
                return

    def _enable_adapter_layers(self) -> None:
        if self.model is None:
            return
        for target in (self.model, getattr(self.model, "base_model", None)):
            enable = getattr(target, "enable_adapter_layers", None)
            if callable(enable):
                enable()
                return

    def _hf_token(self) -> str | None:
        return os.environ.get(self.settings.hf_token_env)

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
            "Generating response prompt_tokens=%s max_new_tokens=%s temperature=%s top_p=%s active_adapter=%s",
            prompt_tokens,
            settings.max_new_tokens,
            settings.temperature,
            settings.top_p,
            self.active_adapter_key,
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
            "base_model_id": self.settings.base_model_id,
            "final_adapter_id": self.settings.final_adapter_id,
            "epoch_adapter_repo_id": self.settings.epoch_adapter_repo_id,
            "active_adapter_key": self.active_adapter_key,
            "active_adapter_label": self.active_adapter_label,
            "loaded_adapters": ",".join(sorted(self.loaded_adapters)),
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

    def _build_adapter_specs(self, settings: Settings) -> dict[str, AdapterSpec]:
        return {
            BASE_ADAPTER_KEY: AdapterSpec(key=BASE_ADAPTER_KEY, label="Base model"),
            "final": AdapterSpec(
                key="final",
                label="Final adapter",
                repo_id=settings.final_adapter_id,
            ),
            "epoch-01": AdapterSpec(
                key="epoch-01",
                label="Epoch 01",
                repo_id=settings.epoch_adapter_repo_id,
                subfolder="epoch-checkpoints/epoch-01",
            ),
            "epoch-02": AdapterSpec(
                key="epoch-02",
                label="Epoch 02",
                repo_id=settings.epoch_adapter_repo_id,
                subfolder="epoch-checkpoints/epoch-02",
            ),
            "epoch-03": AdapterSpec(
                key="epoch-03",
                label="Epoch 03",
                repo_id=settings.epoch_adapter_repo_id,
                subfolder="epoch-checkpoints/epoch-03",
            ),
        }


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
    def base_model_id(self) -> str:
        return self.runner.base_model_id

    @property
    def active_adapter_key(self) -> str:
        return self.runner.active_adapter_key

    @property
    def active_adapter_label(self) -> str:
        return self.runner.active_adapter_label

    def load(self, adapter_key: str | None = None) -> float:
        with self._lock:
            return self.runner.load(adapter_key)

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
