"""One test for each fault that was found and fixed, so that it cannot come back."""
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from faunasense import __main__ as cli
from faunasense import config, data, features, media, report


@pytest.fixture
def variant(ready, tmp_path):
    """The demo settings with a changed clip table, in a folder of its own."""
    cfg, df = ready

    def make(table=df, **settings):
        table.to_csv(tmp_path / "clips.csv", index=False)
        return {**cfg, "metadata": tmp_path / "clips.csv", "runs_dir": tmp_path / "runs", **settings}
    return make


def test_results_are_kept_when_without_rest_is_too_small(ready, variant):
    cfg = variant(ready[1][ready[1]["context"].isin(["play", "rest"])], bootstrap=10)
    cli.cmd_evaluate(cfg, None)
    text = next(cfg["runs_dir"].glob("*/results.md")).read_text(encoding="utf-8")
    assert "## All contexts: 16 clips" in text and "## Without rest: not done" in text


def test_a_bad_table_leaves_no_empty_run_folder(ready, variant):
    cfg = variant(ready[1].assign(dog_id="Tommy"))
    with pytest.raises(SystemExit, match="never a real name"):
        cli.cmd_evaluate(cfg, None)
    assert not cfg["runs_dir"].exists()


@pytest.mark.parametrize("key,typo", [("audio_features", "AST"), ("video_features", "poses"), ("primary_fusion", "late")])
def test_a_typo_in_a_setting_is_refused(key, typo, tmp_path):
    lines = Path("configs/default.yaml").read_text(encoding="utf-8").splitlines()
    (tmp_path / "c.yaml").write_text("\n".join(f"{key}: {typo}" if x.startswith(f"{key}:") else x for x in lines), encoding="utf-8")
    with pytest.raises(SystemExit, match=key):
        config.load(tmp_path / "c.yaml")


def test_changed_feature_settings_need_new_features(ready):
    cfg, df = ready
    features.load(df, cfg)
    with pytest.raises(SystemExit, match="settings changed"):
        features.load(df, {**cfg, "motion_gap_s": 0.5})


def test_blank_rows_from_excel_are_skipped(ready, variant):
    blank = pd.DataFrame([dict.fromkeys(ready[1].columns, "")] * 3)
    cfg = variant(pd.concat([ready[1], blank]))
    assert len(data.read(cfg)) == len(ready[1]) and data.check(data.read(cfg), cfg)[0] == []


def test_one_empty_cell_gives_one_error(ready):
    cfg, df = ready
    bad = df.copy()
    bad.loc[0, "context"] = ""
    assert data.check(bad, cfg)[0] == ["context is empty for 1 clips: ['C0001']"]


def test_evaluate_works_without_git(monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert report.code_version() == "unknown (git is not installed)"


def test_the_model_file_opens_on_any_computer(variant):
    cfg = variant()
    cli.cmd_train(cfg, None)
    saved = pickle.dumps(config.plain(cfg))
    assert b"pathlib" not in saved and b"pathlib" not in (cfg["runs_dir"] / "app_model.joblib").read_bytes()


def test_a_clip_that_cannot_be_used_is_named(ready, variant, tmp_path):
    cfg, df = ready
    one = df.iloc[:2]
    (tmp_path / "clips").mkdir()
    media.ffmpeg("-i", cfg["clips_dir"] / "C0001.mp4", "-an", tmp_path / "clips/C0001.mp4")
    (tmp_path / "clips/C0002.mp4").write_bytes((cfg["clips_dir"] / "C0002.mp4").read_bytes())
    with pytest.raises(SystemExit) as stop:
        features.build(one, variant(clips_dir=tmp_path / "clips", features_dir=tmp_path / "f"))
    assert "C0001: This video has no sound" in str(stop.value) and "C0002" not in str(stop.value)


def test_cut_lists_missing_videos_before_it_starts(ready, variant, tmp_path, monkeypatch):
    cfg = variant(clips_dir=tmp_path / "clips")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="40 videos not found"):
        cli.cmd_cut(cfg, SimpleNamespace(force=False))


@pytest.mark.parametrize("command,says", [(["check"], "inside the project folder"), (["predict", "gone.mp4"], "inside the project folder")])
def test_commands_from_another_folder_explain_themselves(command, says, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["faunasense", *command])
    with pytest.raises(SystemExit, match=says):
        cli.main()
