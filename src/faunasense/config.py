from pathlib import Path

import yaml


def load(path="configs/default.yaml"):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("metadata", "clips_dir", "features_dir", "runs_dir"):
        cfg[key] = Path(cfg[key])
    return cfg
