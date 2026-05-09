from __future__ import annotations

import os
from pathlib import Path


def read_dotenv(path: str | Path = ".env") -> dict[str, str]:
    env_path = Path(path)
    if not env_path.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def get_hf_user() -> str:
    return os.environ.get("HF_USER") or read_dotenv().get("HF_USER", "")


def default_repo_id(dataset_name: str = "converted-dataset") -> str:
    user = get_hf_user()
    if user:
        return f"{user}/{dataset_name}"
    return f"local/{dataset_name}"
