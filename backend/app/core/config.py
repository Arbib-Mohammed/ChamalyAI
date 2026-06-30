from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Chamaliya Chat API"
    app_env: str = "development"
    log_level: str = "INFO"

    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173"

    model_id: str = "ChamalyAI/gemma4-E2B-darija-north-unsloth"
    base_model_id: str = "google/gemma-4-E2B-it"
    final_adapter_id: str = "ChamalyAI/gemma4-E2B-darija-north-unsloth"
    epoch_adapter_repo_id: str = "arbib/darija-gemma-checkpoints"
    model_backend: str = "unsloth"
    hf_token_env: str = "HF_TOKEN2"
    max_seq_length: int = 1024
    load_in_4bit: bool = True
    device: str = "cuda"
    load_model_on_startup: bool = False
    request_timeout_seconds: int = Field(default=180, ge=1)
    inference_controls_path: str | None = None

    default_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    default_top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    default_top_k: int = Field(default=50, ge=0)
    default_max_new_tokens: int = Field(default=1024, ge=1)
    default_min_new_tokens: int = Field(default=1, ge=0)
    default_repetition_penalty: float = Field(default=1.18, ge=0.1)

    # ── RAG settings ──────────────────────────────────────────────────────────
    rag_embedding_model: str = "BounharAbdelaziz/Morocco-Darija-Sentence-Embedding-v0.1"
    rag_collection_name: str = "chamaliya_legal"
    rag_retrieval_top_k: int = Field(default=4, ge=1, le=20)
    rag_base_model_id: str = "ChamalyAI/gemma4-E4B-darija-north-filtered-v2-merged-v3"
    rag_adapter_id: str = "ChamalyAI/gemma4-E4B-darija-north-filtered-v2-merged-v3-raft-adapter"
    rag_max_seq_length: int = 4096
    rag_max_new_tokens: int = Field(default=1024, ge=1)
    rag_temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    rag_top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    rag_top_k_gen: int = Field(default=64, ge=0)
    rag_data_path: str | None = None

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


SettingsDep = Annotated[Settings, Depends(get_settings)]
