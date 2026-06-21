from pydantic import BaseModel, Field


class ModelLoadRequest(BaseModel):
    adapter_key: str | None = Field(default=None, min_length=1)


class ModelStatusResponse(BaseModel):
    loaded: bool
    base_model_id: str
    active_adapter_key: str
    active_adapter_label: str
    model_backend: str
    device: str
    message: str
    details: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class ModelLoadResponse(BaseModel):
    loaded: bool
    base_model_id: str
    active_adapter_key: str
    active_adapter_label: str
    message: str
    load_seconds: float | None = None
