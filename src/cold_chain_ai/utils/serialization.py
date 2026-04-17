from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from cold_chain_ai.config.settings import PATHS


def ensure_model_dir(module_name: str) -> Path:
    path = PATHS.artifacts_models / module_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_report_dir(module_name: str) -> Path:
    path = PATHS.artifacts_reports / module_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_pickle(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(obj, handle)
    return path


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_json(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
