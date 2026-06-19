from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(system|user|assistant)$")
    content: str = Field(min_length=1)


class GenerationSettings(BaseModel):
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0)
    max_new_tokens: int = Field(default=1024, ge=1)
    min_new_tokens: int = Field(default=1, ge=0)
    repetition_penalty: float = Field(default=1.05, ge=0.1)
    do_sample: bool = True


class ChatRequest(BaseModel):
    request_id: str | None = None
    message: str = Field(min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    system_prompt: str | None = None
    generation: GenerationSettings | None = None


class ChatResponse(BaseModel):
    answer: str
    model_id: str
    generation_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cancelled: bool = False


class CancelChatResponse(BaseModel):
    request_id: str
    cancelled: bool
    message: str
