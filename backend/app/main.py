import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.dependencies import get_model_manager


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    logger = logging.getLogger("chamaliya.startup")
    logger.info("Starting %s in %s mode", settings.app_name, settings.app_env)
    logger.info("Configured model_id=%s backend=%s", settings.model_id, settings.model_backend)
    logger.info("Allowed CORS origins: %s", settings.cors_origin_list)

    app = FastAPI(title=settings.app_name)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router)

    @app.on_event("startup")
    def load_model_on_startup() -> None:
        if not settings.load_model_on_startup:
            logger.info("LOAD_MODEL_ON_STARTUP=false. Model will load only after POST /api/model/load.")
            return

        logger.info("LOAD_MODEL_ON_STARTUP=true. Loading model during startup.")
        get_model_manager().load()

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "status": "ok",
            "message": "Chamaliya Chat API is running. Use /api/health for V0 connectivity checks.",
        }

    return app


app = create_app()
