from fastapi import APIRouter

from app.core.config import SettingsDep
from app.schemas.model import ModelStatusResponse

router = APIRouter(prefix="/model", tags=["model"])


@router.get("/status", response_model=ModelStatusResponse)
def model_status(settings: SettingsDep) -> ModelStatusResponse:
    return ModelStatusResponse(
        loaded=False,
        model_id=settings.model_id,
        model_backend=settings.model_backend,
        device=settings.device,
        message="Model loading is planned for V1. V0 only verifies API/frontend connectivity.",
    )
