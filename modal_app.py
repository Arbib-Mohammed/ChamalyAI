from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import modal


APP_NAME = "chamalyai-rag-test"
PROJECT_ROOT = Path(__file__).parent
BACKEND_REMOTE_PATH = "/root/chamalyai/backend"
CACHE_REMOTE_PATH = "/cache"
GPU_TYPE = os.environ.get("MODAL_GPU", "T4")
SECRET_NAME = os.environ.get("MODAL_SECRET_NAME", "chamalyai-hf")
RAG_DATA_ERROR: str | None = None


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install_from_requirements("backend/requirements-modal.txt")
    .add_local_dir(
        PROJECT_ROOT / "backend",
        remote_path=BACKEND_REMOTE_PATH,
        ignore=[
            ".venv",
            "__pycache__",
            "*.pyc",
            ".env",
        ],
    )
)

app = modal.App(APP_NAME, image=image)
cache_volume = modal.Volume.from_name("chamalyai-hf-cache", create_if_missing=True)


def _set_modal_defaults() -> None:
    os.environ.setdefault("APP_ENV", "modal")
    os.environ.setdefault("LOAD_MODEL_ON_STARTUP", "false")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_TOKEN_ENV", "HF_TOKEN2")
    os.environ.setdefault("HF_HOME", f"{CACHE_REMOTE_PATH}/huggingface")
    os.environ.setdefault("HF_HUB_CACHE", f"{CACHE_REMOTE_PATH}/huggingface/hub")
    os.environ.setdefault("TRANSFORMERS_CACHE", f"{CACHE_REMOTE_PATH}/huggingface/transformers")
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", f"{CACHE_REMOTE_PATH}/sentence-transformers")
    os.environ.setdefault("MODAL_CACHE_VOLUME_NAME", "chamalyai-hf-cache")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("CORS_ORIGINS", ",".join([
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://169.254.70.79:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://169.254.70.79:5173",
    ]))

    os.environ.setdefault("RAG_DATASET_ID", "ChamalyAI/rag_data")
    os.environ.setdefault("RAG_DATASET_REPO_TYPE", "dataset")
    os.environ.setdefault("RAG_BASE_MODEL_ID", "ChamalyAI/gemma4-E4B-darija-north-filtered-v2-merged-v3")
    os.environ.setdefault("RAG_ADAPTER_ID", "ChamalyAI/gemma4-E4B-darija-north-filtered-v2-merged-v3-raft-adapter")
    os.environ.setdefault("RAG_MAX_SEQ_LENGTH", "4096")
    os.environ.setdefault("RAG_MAX_NEW_TOKENS", "1024")


def _prepare_rag_data() -> None:
    global RAG_DATA_ERROR
    RAG_DATA_ERROR = None

    if os.environ.get("RAG_DATA_PATH"):
        return

    from huggingface_hub import snapshot_download

    try:
        dataset_dir = snapshot_download(
            repo_id=os.environ["RAG_DATASET_ID"],
            repo_type=os.environ.get("RAG_DATASET_REPO_TYPE", "dataset"),
            token=os.environ.get("HF_TOKEN2"),
            local_dir="/tmp/chamalyai-rag-data",
        )
    except Exception as exc:
        RAG_DATA_ERROR = str(exc)
        return

    json_files = sorted(Path(dataset_dir).rglob("*.json"))
    if not json_files:
        RAG_DATA_ERROR = (
            f"No JSON files found in dataset {os.environ['RAG_DATASET_ID']}. "
            "Set RAG_DATA_PATH manually if your RAG data uses another format."
        )
        return

    os.environ["RAG_DATA_PATH"] = str(json_files[0])


def _modal_config_status() -> dict[str, Any]:
    return {
        "hf_token_present": bool(os.environ.get("HF_TOKEN2")),
        "hf_token_env": os.environ.get("HF_TOKEN_ENV"),
        "rag_data_error": RAG_DATA_ERROR,
        "rag_dataset_id": os.environ.get("RAG_DATASET_ID"),
        "rag_dataset_repo_type": os.environ.get("RAG_DATASET_REPO_TYPE"),
        "rag_data_path": os.environ.get("RAG_DATA_PATH"),
        "rag_embedding_model": os.environ.get("RAG_EMBEDDING_MODEL"),
        "rag_base_model_id": os.environ.get("RAG_BASE_MODEL_ID"),
        "rag_adapter_id": os.environ.get("RAG_ADAPTER_ID"),
        "rag_max_seq_length": os.environ.get("RAG_MAX_SEQ_LENGTH"),
        "rag_max_new_tokens": os.environ.get("RAG_MAX_NEW_TOKENS"),
        "hf_home": os.environ.get("HF_HOME"),
        "hf_hub_cache": os.environ.get("HF_HUB_CACHE"),
    }


@app.function(
    gpu=GPU_TYPE,
    timeout=60 * 60,
    min_containers=_env_int("MODAL_MIN_CONTAINERS", 1),
    max_containers=_env_int("MODAL_MAX_CONTAINERS", 1),
    scaledown_window=_env_int("MODAL_SCALEDOWN_WINDOW", 60 * 60),
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    volumes={CACHE_REMOTE_PATH: cache_volume},
)
@modal.asgi_app()
def fastapi_app():
    import sys

    _set_modal_defaults()
    _prepare_rag_data()

    if BACKEND_REMOTE_PATH not in sys.path:
        sys.path.insert(0, BACKEND_REMOTE_PATH)

    from app.main import app as web_app

    @web_app.get("/modal/gpu")
    def modal_gpu_status() -> dict:
        import torch

        devices = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            devices.append({
                "index": idx,
                "name": props.name,
                "total_memory_gb": round(props.total_memory / 1024**3, 2),
                "allocated_gb": round(torch.cuda.memory_allocated(idx) / 1024**3, 2),
                "reserved_gb": round(torch.cuda.memory_reserved(idx) / 1024**3, 2),
            })

        return {
            "gpu_requested": GPU_TYPE,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "devices": devices,
            **_modal_config_status(),
        }

    @web_app.get("/modal/status")
    def modal_status() -> dict[str, Any]:
        return _modal_config_status()

    @web_app.get("/modal/cache")
    def modal_cache_status() -> dict[str, Any]:
        cache_root = Path(CACHE_REMOTE_PATH)
        files = [path for path in cache_root.rglob("*") if path.is_file()]
        total_bytes = sum(path.stat().st_size for path in files)
        return {
            "cache_root": str(cache_root),
            "file_count": len(files),
            "total_gb": round(total_bytes / 1024**3, 3),
        }

    return web_app
