from fastapi import APIRouter

from app.core.config import SettingsDep
from app.schemas.model import ModelLoadRequest, ModelLoadResponse, ModelStatusResponse
from app.services.dependencies import ModelManagerDep

router = APIRouter(prefix="/model", tags=["model"])


@router.get("/status", response_model=ModelStatusResponse)
def model_status(settings: SettingsDep, model_manager: ModelManagerDep) -> ModelStatusResponse:
    loaded = model_manager.is_loaded
    return ModelStatusResponse(
        loaded=loaded,
        model_id=model_manager.model_id,
        model_subfolder=model_manager.model_subfolder,
        model_backend=settings.model_backend,
        device=settings.device,
        message="Model is loaded." if loaded else "Model is not loaded. Call POST /api/model/load in a GPU environment.",
        details=model_manager.status_details(),
    )


@router.post("/load", response_model=ModelLoadResponse)
def load_model(
    model_manager: ModelManagerDep,
    request: ModelLoadRequest | None = None,
) -> ModelLoadResponse:
    load_seconds = model_manager.load(
        model_id=request.model_id if request else None,
        model_subfolder=request.model_subfolder if request else None,
    )
    return ModelLoadResponse(
        loaded=model_manager.is_loaded,
        model_id=model_manager.model_id,
        model_subfolder=model_manager.model_subfolder,
        message="Model loaded successfully.",
        load_seconds=round(load_seconds, 3),
    )
