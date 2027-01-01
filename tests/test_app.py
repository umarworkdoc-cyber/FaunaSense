"""Opens the real app without a browser and uses it like a student would."""
import shutil
from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

from faunasense import config, features, models, wording

APP = str(Path("app/streamlit_app.py").resolve())


@pytest.fixture(scope="session")
def bundle(ready):
    cfg, df = ready
    A, V = features.load(df, cfg)
    y, dogs = df["context"].to_numpy(dtype=object), df["dog_id"].to_numpy(dtype=object)
    return {"models": models.fit_all(A, V, y, dogs, cfg), "labels": cfg["labels"], "cfg": cfg}


@pytest.fixture
def open_app(ready, bundle, tmp_path, monkeypatch):
    """Returns a function that opens the app with the demo model. Settings can be changed for one test."""
    cfg, _ = ready

    def go(**settings):
        (tmp_path / "runs/demo").mkdir(parents=True)
        joblib.dump({**bundle, "cfg": {**bundle["cfg"], **settings}}, tmp_path / "runs/demo/app_model.joblib")
        (tmp_path / "data/demo").mkdir(parents=True)
        shutil.copytree(cfg["clips_dir"], tmp_path / "data/demo/clips")
        shutil.copy(cfg["metadata"], tmp_path / "data/demo/clips.csv")
        monkeypatch.chdir(tmp_path)
        return AppTest.from_file(APP, default_timeout=60).run()
    return go


def choose_sample(app, label):
    app.radio[0].set_value("Try a made-up sample").run()
    return app.selectbox[0].select(label).run()


def test_without_a_model_the_app_says_what_to_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception and "python -m faunasense demo" in app.code[0].value


def test_sample_clip_gives_an_answer_and_keeps_the_warnings(open_app):
    app = choose_sample(open_app(abstain_below=0.0), "rest")
    assert not app.exception and not app.error
    assert app.header[0].value in {wording.name(c) for c in wording.SITUATIONS}
    assert app.metric[0].value.endswith("%")
    assert any("answers mean nothing" in w.value for w in app.warning)
    assert any("does not translate barks" in c.value for c in app.caption)


def test_low_score_shows_not_enough_evidence(open_app):
    app = choose_sample(open_app(abstain_below=1.01), "play")
    assert not app.exception and app.header[0].value == "Not enough evidence"


def test_every_label_has_plain_words():
    for label in config.load("configs/default.yaml")["labels"]:
        assert wording.name(label) and wording.meaning(label)


@pytest.mark.parametrize("error,says", [
    ("it is 60 seconds long", "too long"), ("ffmpeg failed: Output file does not contain any stream", "no sound"),
    ("x.mp4 has no audio", "no sound"), ("x.mp4 is too short", "too short"), ("something else", "could not be opened")])
def test_video_problems_are_explained_simply(error, says):
    problem, fix = wording.explain_problem(RuntimeError(error))
    assert says in problem and fix


def test_signals_that_disagree_are_named():
    scores = {"audio": {"play": 0.9, "rest": 0.1}, "video": {"play": 0.2, "rest": 0.8}}
    assert "disagree" in wording.compare_signals(scores)
    scores["video"] = {"play": 0.7, "rest": 0.3}
    assert "both point to **Play**" in wording.compare_signals(scores)
