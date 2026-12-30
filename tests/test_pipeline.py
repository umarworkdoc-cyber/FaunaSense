import tracemalloc
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from faunasense import __main__ as cli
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


def moving_video(path, seconds, speed, fps=25):
    """A patterned block moving at a constant speed (pixels per second), turning back at the edges."""
    rng = np.random.default_rng(0)
    wall = cv2.resize(rng.integers(60, 200, (12, 16, 3), dtype=np.uint8), (320, 240), interpolation=cv2.INTER_CUBIC)
    block = cv2.resize(rng.integers(0, 255, (6, 9, 3), dtype=np.uint8), (100, 64), interpolation=cv2.INTER_CUBIC)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(int(seconds * fps)):
        d = speed * i / fps % 400
        x = int(10 + (d if d < 200 else 400 - d))
        frame = wall.copy()
        frame[90:154, x:x + 100] = block
        out.write(frame)
    out.release()
    return path


def test_movement_score_does_not_depend_on_clip_length(tmp_path):
    def score(seconds, speed):
        clip = moving_video(tmp_path / f"{seconds}_{speed}.mp4", seconds, speed)
        return features.video_basic(media.read_pairs(clip, 16, 0.08))[0]
    slow, slow_long, fast, fast_long = score(2, 25), score(14, 25), score(2, 100), score(14, 100)
    assert slow_long == pytest.approx(slow, rel=0.25) and fast_long == pytest.approx(fast, rel=0.25)
    assert max(slow, slow_long) < 0.5 * min(fast, fast_long)


def test_reading_a_long_video_keeps_only_a_few_frames_in_memory(tmp_path):
    clip = moving_video(tmp_path / "long.mp4", 20, 50)       # all 500 frames together would need 115 MB
    tracemalloc.start()
    frames = media.read_frames(clip, 4)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(frames) == 4 and frames[0].shape == (240, 320, 3) and peak < 10e6


def test_changed_clip_times_are_cut_again(ready, tmp_path, monkeypatch, capsys):
    cfg, df = ready
    raw, args = tmp_path / "data" / "raw", SimpleNamespace(force=False)
    raw.mkdir(parents=True)
    (raw / "v.mp4").write_bytes((cfg["clips_dir"] / "C0001.mp4").read_bytes())
    monkeypatch.chdir(tmp_path)
    mine = dict(cfg, metadata=tmp_path / "clips.csv", clips_dir=tmp_path / "clips", features_dir=tmp_path / "f")

    def table(end):
        one = df.iloc[:1].assign(source_file="v.mp4", start_s="0", end_s=end)
        one.to_csv(mine["metadata"], index=False)
        return one

    one = table("1.8")
    cli.cmd_cut(mine, args)
    features.build(one, mine)
    features.load(one, mine)
    cli.cmd_cut(mine, args)
    assert "0 clips cut, 1 already up to date" in capsys.readouterr().out

    one = table("0.9")                                       # a student corrects the end time
    assert any("do not match the times" in e for e in data.check(one, mine)[0])
    with pytest.raises(SystemExit, match="changed after their features"):
        features.load(one, mine)
    cli.cmd_cut(mine, args)
    assert data.check(one, mine)[0] == []
    assert len(media.read_audio(mine["clips_dir"] / "C0001.mp4", 16000)) / 16000 < 1.2


def test_app_refuses_a_long_video(ready, tmp_path):
    cfg, _ = ready
    long = moving_video(tmp_path / "long.mp4", 20, 50)
    with pytest.raises(RuntimeError, match="20 seconds long"):
        cli.predict_clip({"cfg": cfg, "labels": cfg["labels"], "models": None}, long)
