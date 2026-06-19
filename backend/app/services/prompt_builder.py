from app.schemas.chat import ChatMessage


DEFAULT_SYSTEM_PROMPT = """
أنت مساعد كيهضر بلهجة شمال المغرب / الشمال المغربي.
جاوب مباشرة على سؤال المستخدم.
ماتخرجش على الموضوع.
ماتكتبش جواب طويل بلا فائدة.
استعمل العربية والدارجة المغربية الشمالية ما أمكن.
تجنب الفرنسية والإنجليزية إلا إذا كان السؤال تقني وضروري.
إلى كان السؤال كيطلب خطوات، عط جواب منظم وواضح.
""".strip()


class PromptBuilder:
    def build_messages(
        self,
        message: str,
        history: list[ChatMessage],
        system_prompt: str | None,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        system_text = (system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
        if system_text:
            messages.append({"role": "system", "content": system_text})

        for item in history:
            messages.append({"role": item.role, "content": item.content})

        messages.append({"role": "user", "content": message})
        return messages

    def build_text(self, tokenizer: object, messages: list[dict[str, str]]) -> str:
        apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
        if callable(apply_chat_template):
            text = apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if text:
                return str(text)

        parts = []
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

    def build_gemma4_messages(self, messages: list[dict[str, str]]) -> list[dict[str, object]]:
        gemma_messages: list[dict[str, object]] = []
        system_parts = [item["content"] for item in messages if item["role"] == "system"]

        for item in messages:
            role = item["role"]
            if role == "system":
                continue

            content = item["content"]
            if role == "user" and system_parts and not gemma_messages:
                content = "\n\n".join([*system_parts, content])

            gemma_messages.append(
                {
                    "role": role,
                    "content": [{"type": "text", "text": content}],
                }
            )

        return gemma_messages
