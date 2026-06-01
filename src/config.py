"""
Config loader for the spare-parts-rag system.
Reads config.yaml, merges with env vars, provides typed access.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


def load_config(path: Optional[Path] = None) -> dict[str, Any]:
    """Load YAML config, merge with local override if it exists."""
    path = path or DEFAULT_CONFIG_PATH
    with open(path) as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    # Merge local override (for per-machine differences, secrets, etc.)
    local = path.with_stem("config.local")
    if local.exists():
        with open(local) as f:
            local_cfg = yaml.safe_load(f) or {}
        _deep_merge(cfg, local_cfg)

    # Env var overrides
    if os.getenv("SPARE_PARTS_SOURCE_DIR"):
        cfg.setdefault("ingestion", {})["source_dir"] = os.environ["SPARE_PARTS_SOURCE_DIR"]

    return cfg


def _deep_merge(base: dict, override: dict) -> None:
    """Recursively merge override into base."""
    for key, val in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
