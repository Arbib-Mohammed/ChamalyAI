"""
RAG model runner — separate from the chat ModelManager.

Uses FastModel (newer Unsloth API used by the RAFT notebook) to load
the configured RAG base model + the configured RAFT LoRA adapter.

This is intentionally independent of UnslothModelRunner / ModelManager
because the RAG base model differs from the chat base model.
"""

import logging
import os
import time
from typing import Any

from app.core.config import Settings

logger = logging.getLogger(__name__)

_ANSWER_MARKER = "### الجواب:"

RAG_SYSTEM_PROMPT = (
    "نتا مساعد قانوني مغربي، خاصك تجاوب غير بالدارجة المغربية الشمالية (الجبلية). "
    "غادي توصل لسؤال ومجموعة ديال الوثائق القانونية اللي جابهم نظام بحث (retrieval) -- "
    "وعارف بلي بعض هاد الوثائق يمكن ميكونوش عندهم علاقة بالسؤال (وثائق مشتتة).\n"
    "الخطوات اللي خاصك تتبع:\n"
    "1) فكر خطوة بخطوة باش تعرف شنو من الوثائق فيه جواب السؤال وشنو لا -- حط هاد التفكير تحت '### التفكير:'.\n"
    "2) من بعد، عطي الجواب النهائي بالدارجة الشمالية تحت '### الجواب:'.\n"
    "إلا ماكايناش حتى وثيقة عندها علاقة بالسؤال، قول ليه بصراحة وما تختراعش جواب."
)


RAG_DOCUMENT_USE_PROMPT = (
    "إلا كانت الوثائق كتجاوب غير على جزء من السؤال، عطي جواب جزئي واضح وبيّن الحدود ديال الوثائق بلا ما ترفض الجواب بسرعة.\n"
    "استعمل النصوص القانونية اللي ف الوثائق كمصدر أساسي، وما تقولش ماعارفش إلا إلا كانت الوثائق كاملة بعيدة على الموضوع.\n"
    "إلى كان السؤال على المستهلك، السلعة، البيع، الإرجاع، التراجع، الضمان، العيب، اللون، اللبس، ولا تبديل السلعة، قلب ف الوثائق على هاد المفاهيم قبل الحكم."
)


def _format_docs_block(articles: list[dict]) -> str:
    """Convert retrieved article dicts into the [وثيقة N] block the model expects."""
    parts: list[str] = []
    for i, art in enumerate(articles):
        header = f"{art.get('law_reference', '')} — {art.get('article_number', art['id'])}"
        parts.append(f"[وثيقة {i + 1}] {header}\n{art['text']}")
    return "\n\n".join(parts)


def _extract_answer(raw: str) -> str:
    """Return only the text that follows ### الجواب:, stripping the thinking block."""
    idx = raw.find(_ANSWER_MARKER)
    if idx != -1:
        return raw[idx + len(_ANSWER_MARKER):].strip()
    # Fallback: return the full output if the marker is absent
    return raw.strip()


class RagModelResult:
    def __init__(self, answer: str, prompt_tokens: int | None, completion_tokens: int | None) -> None:
        self.answer = answer
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class RagModelRunner:
    """
    Loads the RAG-specific base model + RAFT LoRA adapter via Unsloth FastModel.
    Kept separate from UnslothModelRunner because it uses a different base model.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self._loaded_at: float | None = None
        self._load_seconds: float | None = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self) -> float:
        if self.is_ready:
            logger.info("RAG model already loaded — skipping reload.")
            return 0.0

        started = time.perf_counter()
        logger.info(
            "Loading RAG base model: %s with RAFT adapter: %s",
            self.settings.rag_base_model_id,
            self.settings.rag_adapter_id,
        )

        try:
            from huggingface_hub import login, snapshot_download
            from unsloth import FastModel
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
                "HF token env var %s is not set. Public models may still load.",
                self.settings.hf_token_env,
            )

        model, tokenizer = FastModel.from_pretrained(
            model_name=self.settings.rag_base_model_id,
            max_seq_length=self.settings.rag_max_seq_length,
            load_in_4bit=True,
            dtype=None,
            token=hf_token,
        )
        logger.info("RAG base model loaded. Loading RAFT adapter…")

        adapter_source = self.settings.rag_adapter_id
        if hf_token and not os.path.exists(adapter_source):
            adapter_source = snapshot_download(
                repo_id=self.settings.rag_adapter_id,
                repo_type="model",
                token=hf_token,
            )
            logger.info("RAFT adapter downloaded to %s", adapter_source)

        model.load_adapter(adapter_source)
        logger.info("RAFT adapter loaded.")

        FastModel.for_inference(model)

        self.model = model
        self.tokenizer = tokenizer
        self._loaded_at = time.time()
        elapsed = time.perf_counter() - started
        self._load_seconds = elapsed
        logger.info("RAG model ready in %.2fs.", elapsed)
        return elapsed

    def generate(self, articles: list[dict], query: str) -> RagModelResult:
        if not self.is_ready:
            raise RuntimeError("RAG model is not loaded. Call POST /api/rag/load first.")

        import torch

        docs_block = _format_docs_block(articles)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": RAG_SYSTEM_PROMPT + "\n" + RAG_DOCUMENT_USE_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"### الوثائق:\n{docs_block}\n\n### السؤال:\n{query}",
                    }
                ],
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text=prompt, return_tensors="pt").to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.settings.rag_max_new_tokens,
                temperature=self.settings.rag_temperature,
                top_p=self.settings.rag_top_p,
                top_k=self.settings.rag_top_k_gen,
            )

        completion_ids = out[0][prompt_tokens:]
        raw_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        answer = _extract_answer(raw_text)

        return RagModelResult(
            answer=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(completion_ids.shape[-1]),
        )

    def _hf_token(self) -> str | None:
        return os.environ.get(self.settings.hf_token_env)
