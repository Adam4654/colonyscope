"""Read configs/*.yaml and turn the relative paths in them into absolute paths."""
from pathlib import Path

import yaml

# This file is <project root>/src/abeye/config.py; three levels up is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Turn every entry under paths into an absolute path starting from the project root
    for k, v in cfg.get("paths", {}).items():
        p = Path(v)
        cfg["paths"][k] = p if p.is_absolute() else PROJECT_ROOT / p
    return cfg
