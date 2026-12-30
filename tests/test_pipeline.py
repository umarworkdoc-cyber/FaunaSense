import numpy as np
import pandas as pd
import pytest

from faunasense import config, data, demo, features, media, models


@pytest.fixture(scope="session")
def ready(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    cfg = config.load("configs/demo.yaml")
    cfg.update(metadata=root / "clips.csv", clips_dir=root / "clips", features_dir=root / "f", bootstrap=50)
    demo.make(cfg, dogs=4, per_label=2)
    df = data.read(cfg)
    features.build(df, cfg)
    return cfg, df


def test_demo_table_is_valid(ready):
    cfg, df = ready
    assert data.check(df, cfg)[0] == []


@pytest.mark.parametrize("column,value,message", [
    ("dog_id", "Tommy", "never a real name"), ("context", "angry", "unknown context"),
    ("consent_ref", "", "consent_ref is empty"), ("end_s", "0", "after start_s"), ("clip_id", "C0002", "repeated")])
def test_bad_rows_are_caught(ready, column, value, message):
    cfg, df = ready
    bad = df.copy()
    bad.loc[0, column] = value
    assert any(message in e for e in data.check(bad, cfg, need_clips=False)[0])


def test_poor_and_unclear_are_not_trained_on(ready):
    cfg, df = ready
    bad = df.copy()
    bad.loc[0, "quality"] = "poor"
    bad.loc[1, "context"] = "unclear"
    assert len(data.usable(bad, cfg)) == len(df) - 2


def test_test_dog_is_never_in_training(ready, monkeypatch):
    cfg, df = ready
    A, V = features.load(df, cfg)
    y, dogs = df["context"].to_numpy(dtype=object), df["dog_id"].to_numpy(dtype=object)
    seen, real = [], models.fit_all
    monkeypatch.setattr(models, "fit_all", lambda a, v, yy, dd, c: seen.append(set(dd)) or real(a, v, yy, dd, c))
    P = models.leave_one_dog_out(A, V, y, dogs, cfg["labels"], cfg)
    for held_out, trained in zip(np.unique(dogs), seen):
        assert held_out not in trained and len(trained) == 3
    assert np.allclose(P["fusion_late"].sum(1), 1)


def test_useless_features_do_not_support_h1():
    rng = np.random.default_rng(0)
    y = np.array(["a", "b"] * 40, dtype=object)
    dogs = np.repeat([f"D{i:02d}" for i in range(8)], 10).astype(object)
    cfg = dict(seed=0, C_grid=[0.1], bootstrap=200, primary_fusion="fusion_late")
    P = models.leave_one_dog_out(rng.normal(size=(80, 5)), rng.normal(size=(80, 5)), y, dogs, ["a", "b"], cfg)
    assert not models.compare(y, P, dogs, ["a", "b"], cfg)["supported"]


def test_cut_and_silent_video(ready, tmp_path):
    cfg, df = ready
    src = cfg["clips_dir"] / "C0001.mp4"
    media.cut(src, 0.5, 1.5, tmp_path / "x.mp4")
    assert 0.8 < len(media.read_audio(tmp_path / "x.mp4", 16000)) / 16000 < 1.3
    media.ffmpeg("-i", src, "-an", tmp_path / "mute.mp4")
    with pytest.raises(RuntimeError):
        media.read_audio(tmp_path / "mute.mp4", 16000)


def test_pose_vector_handles_missing_dog():
    kp, box = np.random.rand(4, 24, 3), np.tile([0, 0, 10, 10], (4, 1)).astype(float)
    kp[1], box[1] = np.nan, np.nan
    full = features.pose_vector(kp, box)
    none = features.pose_vector(np.full((4, 24, 3), np.nan), np.full((4, 4), np.nan))
    assert full.shape == none.shape and np.isfinite(full).all()


def test_agreement(ready):
    n, same, kappa, diff = data.agreement(ready[1])
    assert n == len(ready[1]) and 0 < kappa < 1 and len(diff)
