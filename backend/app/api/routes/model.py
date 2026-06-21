from fastapi import APIRouter, HTTPException, status

from app.core.config import SettingsDep
from app.schemas.model import ModelLoadRequest, ModelLoadResponse, ModelStatusResponse
from app.services.dependencies import ModelManagerDep

router = APIRouter(prefix="/model", tags=["model"])


@router.get("/status", response_model=ModelStatusResponse)
def model_status(settings: SettingsDep, model_manager: ModelManagerDep) -> ModelStatusResponse:
    loaded = model_manager.is_loaded
    return ModelStatusResponse(
        loaded=loaded,
        base_model_id=model_manager.base_model_id,
        active_adapter_key=model_manager.active_adapter_key,
        active_adapter_label=model_manager.active_adapter_label,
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
    try:
        load_seconds = model_manager.load(
            adapter_key=request.adapter_key if request else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return ModelLoadResponse(
        loaded=model_manager.is_loaded,
        base_model_id=model_manager.base_model_id,
        active_adapter_key=model_manager.active_adapter_key,
        active_adapter_label=model_manager.active_adapter_label,
        message="Model loaded successfully.",
        load_seconds=round(load_seconds, 3),
    )
