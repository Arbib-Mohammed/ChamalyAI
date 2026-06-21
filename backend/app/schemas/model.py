from pydantic import BaseModel, Field


class ModelLoadRequest(BaseModel):
    model_id: str | None = Field(default=None, min_length=1)
    model_subfolder: str | None = Field(default=None, min_length=1)


class ModelStatusResponse(BaseModel):
    loaded: bool
    model_id: str
    model_subfolder: str | None = None
    model_backend: str
    device: str
    message: str
    details: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class ModelLoadResponse(BaseModel):
    loaded: bool
    model_id: str
    model_subfolder: str | None = None
    message: str
    load_seconds: float | None = None
