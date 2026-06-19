from fastapi import APIRouter

from app.core.config import SettingsDep
from app.schemas.health import HealthResponse

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=HealthResponse)
def health(settings: SettingsDep) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        model_id=settings.model_id,
        model_backend=settings.model_backend,
    )
