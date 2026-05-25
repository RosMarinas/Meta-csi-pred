from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    suffix = manifest_path.suffix.lower()

    with manifest_path.open("r", encoding="utf-8") as handle:
        if suffix == ".json":
            manifest = json.load(handle)
        elif suffix in {".yaml", ".yml"}:
            manifest = yaml.safe_load(handle)
        else:
            raise ValueError(f"Unsupported manifest extension: {manifest_path.suffix}")

    if manifest is None:
        return {}
    if not isinstance(manifest, dict):
        raise ValueError("manifest must contain a mapping at the top level")
    return manifest


def save_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    manifest_path = Path(path)
    suffix = manifest_path.suffix.lower()

    with manifest_path.open("w", encoding="utf-8") as handle:
        if suffix == ".json":
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
        elif suffix in {".yaml", ".yml"}:
            yaml.safe_dump(manifest, handle, sort_keys=False)
        else:
            raise ValueError(f"Unsupported manifest extension: {manifest_path.suffix}")
