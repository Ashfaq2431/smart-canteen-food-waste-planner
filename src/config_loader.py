"""Configuration loading and validation utilities for ML-05."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "project_config.yaml"


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load YAML project configuration and validate required sections."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    required_top = {"project", "data", "safety", "items"}
    missing = required_top - set(cfg.keys())
    if missing:
        raise ValueError(f"Missing required config sections: {sorted(missing)}")

    for item_id, item_cfg in cfg["items"].items():
        if item_cfg["unit_cost"] <= 0 or item_cfg["selling_price"] <= item_cfg["unit_cost"]:
            raise ValueError(f"Invalid unit economics for {item_id}")
        if item_cfg["shelf_life_hours"] <= 0 or item_cfg["max_batch_cap"] <= 0:
            raise ValueError(f"Invalid food-safety constraint for {item_id}")

    return cfg
