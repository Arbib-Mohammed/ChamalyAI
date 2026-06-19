import logging

from fastapi import APIRouter, HTTPException, status

from app.schemas.chat import CancelChatResponse, ChatRequest, ChatResponse
from app.services.dependencies import GenerationServiceDep, ModelManagerDep
from app.services.model_loader import ModelNotLoadedError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    model_manager: ModelManagerDep,
    generation_service: GenerationServiceDep,
) -> ChatResponse:
    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Call POST /api/model/load after installing model dependencies.",
        )

    try:
        return generation_service.generate_chat_response(request)
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        logger.exception("Generation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Generation failed: {exc}",
        ) from exc


@router.post("/cancel/{request_id}", response_model=CancelChatResponse)
def cancel_chat(request_id: str, model_manager: ModelManagerDep) -> CancelChatResponse:
    cancelled = model_manager.cancel(request_id)
    return CancelChatResponse(
        request_id=request_id,
        cancelled=cancelled,
        message="Cancellation requested." if cancelled else "No active generation found for this request_id.",
    )
