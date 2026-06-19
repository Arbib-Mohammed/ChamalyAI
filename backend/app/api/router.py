from fastapi import APIRouter

from app.api.routes import chat, health, model

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(model.router)
api_router.include_router(chat.router)
