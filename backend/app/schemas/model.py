from pydantic import BaseModel, Field


class ModelStatusResponse(BaseModel):
    loaded: bool
    model_id: str
    model_backend: str
    device: str
    message: str
    details: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class ModelLoadResponse(BaseModel):
    loaded: bool
    model_id: str
    message: str
    load_seconds: float | None = None
