from pydantic import BaseModel


class ModelStatusResponse(BaseModel):
    loaded: bool
    model_id: str
    model_backend: str
    device: str
    message: str
