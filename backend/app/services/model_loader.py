import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings
from app.core.inference_controls import InferenceControls, load_inference_controls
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

        controls = load_inference_controls(self.settings.inference_controls_path)
        prompt_text = self._build_prompt_text(messages)
        inputs = self._tokenize_prompt(prompt_text, controls)
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.model.device)
        elif hasattr(self.model, "device"):
            inputs = {key: value.to(self.model.device) for key, value in inputs.items()}

        prompt_tokens = int(inputs["input_ids"].shape[-1])
        generation_values = self._generation_values(settings, messages, controls)
        logger.info(
            "Generating response prompt_tokens=%s max_new_tokens=%s temperature=%s top_p=%s active_adapter=%s",
            prompt_tokens,
            generation_values["max_new_tokens"],
            generation_values["temperature"],
            generation_values["top_p"],
            self.active_adapter_key,
        )

        stopping_criteria = self._build_stopping_criteria(controls)
        if cancel_event is not None:
            stopping_criteria.append(CancellationStoppingCriteria())

        generation_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": generation_values["max_new_tokens"],
            "min_new_tokens": settings.min_new_tokens,
            "do_sample": generation_values["do_sample"],
            "repetition_penalty": generation_values["repetition_penalty"],
            "no_repeat_ngram_size": generation_values["no_repeat_ngram_size"],
            "use_cache": generation_values["use_cache"],
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": generation_values["eos_token_id"],
            "stopping_criteria": stopping_criteria,
        }
        if generation_values["do_sample"]:
            generation_kwargs["temperature"] = generation_values["temperature"]
            generation_kwargs["top_p"] = generation_values["top_p"]
            generation_kwargs["top_k"] = generation_values["top_k"]

        with torch.inference_mode():
            output_ids = self.model.generate(**generation_kwargs)

        completion_ids = output_ids[0][prompt_tokens:]
        raw_text = self._decode_tokens(completion_ids)
        text = self._clean_response(raw_text, controls)
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(completion_ids.shape[-1]),
            cancelled=bool(cancel_event and cancel_event.is_set()),
        )

    def _tokenize_prompt(self, prompt_text: str, controls: InferenceControls) -> Any:
        base_kwargs: dict[str, Any] = {"return_tensors": "pt"}
        if controls.tokenization.get("truncation", True):
            base_kwargs["truncation"] = True
            base_kwargs["max_length"] = self.settings.max_seq_length

        if controls.tokenization.get("call_with_media_placeholders", True):
            try:
                return self.tokenizer(text=prompt_text, images=None, videos=None, **base_kwargs)
            except TypeError:
                pass

        return self.tokenizer(prompt_text, **base_kwargs)

    def _generation_values(
        self,
        request_settings: GenerationSettings,
        messages: list[dict[str, str]],
        controls: InferenceControls,
    ) -> dict[str, Any]:
        generation = controls.generation
        request_can_override_sampling = bool(generation.get("request_can_override_sampling", True))
        request_can_override_max = bool(generation.get("request_can_override_max_new_tokens", False))

        temperature = (
            request_settings.temperature
            if request_can_override_sampling
            else float(generation.get("temperature", request_settings.temperature))
        )
        top_p = request_settings.top_p if request_can_override_sampling else float(generation.get("top_p", request_settings.top_p))
        top_k = int(generation.get("top_k", request_settings.top_k))
        repetition_penalty = float(generation.get("repetition_penalty", request_settings.repetition_penalty))
        no_repeat_ngram_size = int(generation.get("no_repeat_ngram_size", 0))
        do_sample = bool(request_settings.do_sample if request_can_override_sampling else temperature > 0.0)

        if generation.get("dynamic_max_new_tokens", True):
            max_new_tokens = self._estimate_max_new_tokens(messages, controls)
        elif request_can_override_max:
            max_new_tokens = request_settings.max_new_tokens
        else:
            max_new_tokens = int(generation.get("max_new_tokens", request_settings.max_new_tokens))

        hard_stop_ids, _ = self._build_stop_ids(controls)
        eos_token_id: int | list[int] | None
        if controls.stopping.get("use_hard_stop_ids_as_eos", True) and hard_stop_ids:
            eos_token_id = hard_stop_ids
        else:
            eos_token_id = self._get_eos_token_id()

        return {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "use_cache": bool(generation.get("use_cache", True)),
            "eos_token_id": eos_token_id,
        }

    def _estimate_max_new_tokens(self, messages: list[dict[str, str]], controls: InferenceControls) -> int:
        dynamic = controls.dynamic_max_tokens
        text = " ".join(item["content"] for item in messages if item.get("role") == "user").lower()
        word_count = len(text.split())
        long_keywords = [str(item).lower() for item in dynamic.get("long_keywords", [])]
        short_keywords = [str(item).lower() for item in dynamic.get("short_keywords", [])]
        is_long = any(keyword in text for keyword in long_keywords)
        is_short = any(keyword in text for keyword in short_keywords)

        if is_long and word_count >= 8:
            return int(dynamic.get("long", 380))
        if is_long:
            return int(dynamic.get("medium", 220))
        if is_short and word_count <= 5:
            return int(dynamic.get("very_short", 80))
        if word_count <= 5:
            return int(dynamic.get("short", 120))
        if word_count <= 15:
            return int(dynamic.get("medium", 220))
        return int(dynamic.get("long", 380))

    def _build_stopping_criteria(self, controls: InferenceControls) -> Any:
        from transformers import StoppingCriteria, StoppingCriteriaList

        hard_stop_ids, soft_stop_ids = self._build_stop_ids(controls)

        class StopOnTokenIds(StoppingCriteria):
            def __init__(self, stop_ids: list[int]) -> None:
                self.stop_ids = set(stop_ids)

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                return bool(self.stop_ids and input_ids[0][-1].item() in self.stop_ids)

        class StopOnBadPattern(StoppingCriteria):
            def __init__(self, trigger_ids: list[int], min_new_tokens: int) -> None:
                self.trigger_ids = set(trigger_ids)
                self.min_new_tokens = min_new_tokens
                self.count = 0

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                self.count += 1
                if self.count < self.min_new_tokens:
                    return False
                return bool(self.trigger_ids and input_ids[0][-1].item() in self.trigger_ids)

        class StopOnRepetition(StoppingCriteria):
            def __init__(self, ngram_size: int, window: int, min_repeated_ngrams: int) -> None:
                self.ngram_size = ngram_size
                self.window = window
                self.min_repeated_ngrams = min_repeated_ngrams

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                ids = input_ids[0][-self.window :].tolist()
                if len(ids) < self.ngram_size * 2:
                    return False
                ngrams = [tuple(ids[index : index + self.ngram_size]) for index in range(len(ids) - self.ngram_size + 1)]
                repeated = len(ngrams) - len(set(ngrams))
                return repeated >= self.min_repeated_ngrams

        criteria = StoppingCriteriaList()
        if hard_stop_ids:
            criteria.append(StopOnTokenIds(hard_stop_ids))
        if soft_stop_ids:
            criteria.append(
                StopOnBadPattern(
                    soft_stop_ids,
                    min_new_tokens=int(controls.stopping.get("soft_stop_min_new_tokens", 15)),
                )
            )
        repetition = controls.repetition_stop
        if repetition.get("enabled", True):
            criteria.append(
                StopOnRepetition(
                    ngram_size=int(repetition.get("ngram_size", 4)),
                    window=int(repetition.get("window", 70)),
                    min_repeated_ngrams=int(repetition.get("min_repeated_ngrams", 2)),
                )
            )
        return criteria

    def _build_stop_ids(self, controls: InferenceControls) -> tuple[list[int], list[int]]:
        hard_stop = set()
        soft_stop = set()

        eos = self._get_eos_token_id()
        if eos is not None:
            hard_stop.add(eos)

        for token in controls.stopping.get("hard_stop_token_strings", []):
            token_id = self._get_token_id(str(token))
            if token_id is not None:
                hard_stop.add(token_id)

        for token in controls.stopping.get("soft_stop_token_strings", []):
            token_id = self._get_token_id(str(token))
            if token_id is not None:
                soft_stop.add(token_id)

        return list(hard_stop), list(soft_stop)

    def _get_eos_token_id(self) -> int | None:
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            return int(self.tokenizer.eos_token_id)
        inner = getattr(self.tokenizer, "tokenizer", None)
        if getattr(inner, "eos_token_id", None) is not None:
            return int(inner.eos_token_id)
        return None

    def _get_token_id(self, token: str) -> int | None:
        try:
            tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
            ids = tokenizer.encode(token, add_special_tokens=False)
            return int(ids[0]) if len(ids) == 1 else None
        except Exception:
            return None

    def _decode_tokens(self, tokens: Any) -> str:
        decode = getattr(self.tokenizer, "decode", None)
        if callable(decode):
            return str(decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True)).strip()
        inner = getattr(self.tokenizer, "tokenizer", None)
        inner_decode = getattr(inner, "decode", None)
        if callable(inner_decode):
            return str(inner_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True)).strip()
        raise AttributeError("Tokenizer does not expose decode.")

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
            "inference_controls_path": self.settings.inference_controls_path or "app/core/inference_controls.json",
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

    def _clean_response(self, text: str | None, controls: InferenceControls) -> str:
        if not text:
            return ""

        cleaned = str(text).strip()
        cleanup = controls.cleanup
        for marker in cleanup.get("cut_strings", []):
            index = cleaned.find(str(marker))
            if index != -1:
                cleaned = cleaned[:index]

        for pattern in cleanup.get("cut_regex", []):
            match = re.search(str(pattern), cleaned)
            if match:
                cleaned = cleaned[: match.start()]

        cleaned = re.sub(r"(?:<\|?turn\|?>)+", "", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)

        if cleanup.get("trim_to_sentence_end", True):
            sentence_end_chars = str(cleanup.get("sentence_end_chars", ".!؟،\n"))
            cleaned = cleaned.strip()
            if cleaned and cleaned[-1] not in sentence_end_chars:
                escaped = re.escape(sentence_end_chars)
                matches = list(re.finditer(f"[{escaped}]", cleaned))
                if matches:
                    cleaned = cleaned[: matches[-1].end()]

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
