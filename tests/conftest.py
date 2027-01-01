"""Fake clips shared by all tests, made once."""
import pytest

from faunasense import config, data, demo, features


@pytest.fixture(scope="session")
def ready(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    cfg = config.load("configs/demo.yaml")
    cfg.update(metadata=root / "clips.csv", clips_dir=root / "clips", features_dir=root / "f", bootstrap=50)
    demo.make(cfg, dogs=4, per_label=2)
    df = data.read(cfg)
    features.build(df, cfg)
    return cfg, df
