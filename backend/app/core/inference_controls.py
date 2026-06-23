import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


DEFAULT_CONTROLS_PATH = Path(__file__).with_name("inference_controls.json")


@dataclass(frozen=True)
class InferenceControls:
    raw: dict[str, Any]

    @property
    def generation(self) -> dict[str, Any]:
        return self.raw.get("generation", {})

    @property
    def dynamic_max_tokens(self) -> dict[str, Any]:
        return self.raw.get("dynamic_max_tokens", {})

    @property
    def stopping(self) -> dict[str, Any]:
        return self.raw.get("stopping", {})

    @property
    def repetition_stop(self) -> dict[str, Any]:
        return self.raw.get("repetition_stop", {})

    @property
    def cleanup(self) -> dict[str, Any]:
        return self.raw.get("cleanup", {})

    @property
    def tokenization(self) -> dict[str, Any]:
        return self.raw.get("tokenization", {})


def load_inference_controls(path: str | None = None) -> InferenceControls:
    controls_path = Path(path).expanduser() if path else DEFAULT_CONTROLS_PATH
    if not controls_path.is_absolute():
        controls_path = Path.cwd() / controls_path

    try:
        with controls_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        logger.warning("Inference controls file not found: %s. Using empty controls.", controls_path)
        data = {}
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid inference controls JSON: {controls_path}: {exc}") from exc

    return InferenceControls(raw=data)
