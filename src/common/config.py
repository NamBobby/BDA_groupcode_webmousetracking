"""Load project configuration from conf/project.yaml."""
from pathlib import Path
from typing import Any, Dict
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "conf" / "project.yaml"


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML config and resolve relative data paths against PROJECT_ROOT."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k, v in cfg.get("paths", {}).items():
        p = Path(v)
        if not p.is_absolute():
            cfg["paths"][k] = str(PROJECT_ROOT / p)
    return cfg
