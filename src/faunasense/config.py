"""Read and check the settings file."""
from pathlib import Path

import yaml

PATHS = ("metadata", "clips_dir", "features_dir", "runs_dir")
CHOICES = {"audio_features": ("basic", "ast"), "video_features": ("basic", "pose"),
           "primary_fusion": ("fusion_late", "fusion_early")}
REQUIRED = (*PATHS, *CHOICES, "labels", "frames_per_clip", "motion_gap_s", "sample_rate", "seed", "C_grid",
            "abstain_below", "bootstrap", "min_dogs_per_label")


def load(path="configs/default.yaml"):
    if not Path(path).exists():
        raise SystemExit(f"{path} not found. Open the terminal inside the project folder and try again.")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    missing = [key for key in REQUIRED if key not in cfg]
    if missing:
        raise SystemExit(f"{path} has no value for: {', '.join(missing)}")
    for key, allowed in CHOICES.items():      # a typo here would otherwise run the wrong experiment
        if cfg[key] not in allowed:
            raise SystemExit(f"{path}: {key} must be {' or '.join(allowed)}, not {cfg[key]!r}")
    for key in PATHS:
        cfg[key] = Path(cfg[key])
    return cfg


def plain(cfg):
    """The settings with paths as text, so a saved file opens on any computer (Windows, Mac or Linux)."""
    return {key: value.as_posix() if isinstance(value, Path) else value for key, value in cfg.items()}
