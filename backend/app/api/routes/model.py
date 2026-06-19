from fastapi import APIRouter

from app.core.config import SettingsDep
from app.schemas.model import ModelLoadResponse, ModelStatusResponse
from app.services.dependencies import ModelManagerDep

router = APIRouter(prefix="/model", tags=["model"])


@router.get("/status", response_model=ModelStatusResponse)
def model_status(settings: SettingsDep, model_manager: ModelManagerDep) -> ModelStatusResponse:
    loaded = model_manager.is_loaded
    return ModelStatusResponse(
        loaded=loaded,
        model_id=settings.model_id,
        model_backend=settings.model_backend,
        device=settings.device,
        message="Model is loaded." if loaded else "Model is not loaded. Call POST /api/model/load in a GPU environment.",
        details=model_manager.status_details(),
    )


@router.post("/load", response_model=ModelLoadResponse)
def load_model(settings: SettingsDep, model_manager: ModelManagerDep) -> ModelLoadResponse:
    load_seconds = model_manager.load()
    return ModelLoadResponse(
        loaded=model_manager.is_loaded,
        model_id=settings.model_id,
        message="Model loaded successfully.",
        load_seconds=round(load_seconds, 3),
    )
