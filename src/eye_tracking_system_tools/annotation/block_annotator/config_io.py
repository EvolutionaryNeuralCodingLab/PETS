"""YAML config load/save for the Block Annotator."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from eye_tracking_system_tools.annotation.shared.models import AnnotatorConfig

DEFAULT_CONFIG_NAME = "annotator_config.yaml"


def default_config_path(output_folder: Path) -> Path:
    return Path(output_folder) / DEFAULT_CONFIG_NAME


def config_template_dict() -> dict:
    return AnnotatorConfig().to_dict()


def ensure_config_template(output_folder: Path) -> Path:
    """Create annotator_config.yaml in output_folder if missing."""
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    path = default_config_path(output_folder)
    if not path.exists():
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config_template_dict(), f, sort_keys=False)
    return path


def load_config(path: Path | None, output_folder: Path) -> AnnotatorConfig:
    if path is None:
        path = ensure_config_template(output_folder)
    else:
        path = Path(path)
        if not path.exists():
            path = ensure_config_template(output_folder)

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return AnnotatorConfig.from_dict(data)


def save_config(path: Path, config: AnnotatorConfig) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if path.exists():  # keep anything else that was written in the file
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    data.update(config.to_dict())
    # Written beside the file and then swapped in, so a crash never leaves half a file.
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    os.replace(tmp, path)
