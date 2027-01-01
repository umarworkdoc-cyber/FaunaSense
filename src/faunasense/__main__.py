"""Commands. Run: python -m faunasense <command> [--config configs/default.yaml]"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from . import config, data, demo, features, media, models, predict, report

RAW = Path("data/raw")
MIN_DOGS, MIN_CONTEXTS = 3, 2      # fewer than this cannot give a fair test


# ---- shared steps ----
def _checked_table(cfg, need_clips=True):
    """The clip table, or stop with the list of things to fix."""
    df = data.read(cfg)
    errors, warnings = data.check(df, cfg, need_clips)
    if errors:
        raise SystemExit("Data check failed:\n- " + "\n- ".join(errors))
    for w in warnings:
        print("WARNING", w)
    return df


def _too_small(df):
    """Why this table cannot give a fair test, or None."""
    dogs, contexts = df["dog_id"].nunique(), df["context"].nunique()
    if dogs < MIN_DOGS or contexts < MIN_CONTEXTS:
        return (f"Need at least {MIN_DOGS} dogs and {MIN_CONTEXTS} contexts to run a fair test. "
                f"There are {dogs} dogs and {contexts} contexts.")
    return None


def _inputs(df, cfg):
    """Everything the models need: audio, video, answers, dogs, label order."""
    audio, video = features.load(df, cfg)
    labels = [c for c in cfg["labels"] if c in set(df["context"])]
    return audio, video, df["context"].to_numpy(dtype=object), df["dog_id"].to_numpy(dtype=object), labels


# ---- commands ----
def cmd_check(cfg, args):
    df = data.read(cfg)
    errors, warnings = data.check(df, cfg, need_clips=not args.table_only)
    for e in errors:
        print("ERROR  ", e)
    for w in warnings:
        print("WARNING", w)
    if not errors:
        good = data.usable(df, cfg)
        print(f"\n{len(good)} usable clips from {good['dog_id'].nunique()} dogs")
        print(pd.crosstab(good["dog_id"], good["context"]).to_string())
    print("\nRESULT:", "fix the errors first" if errors else "OK")
    raise SystemExit(1 if errors else 0)


def cmd_cut(cfg, args):
    df, log = _checked_table(cfg, need_clips=False), data.cut_log(cfg)
    todo = []
    for clip, wanted in zip(df.itertuples(), data.sources(df)):
        out = cfg["clips_dir"] / f"{clip.clip_id}.mp4"
        if args.force or not out.exists() or log.get(clip.clip_id) != wanted:
            todo.append((clip, wanted, out))
    missing = sorted({clip.source_file for clip, _, _ in todo if not (RAW / clip.source_file).exists()})
    if missing:
        raise SystemExit(f"{len(missing)} videos not found in {RAW.as_posix()}: {', '.join(missing[:5])}")
    for clip, wanted, out in todo:
        media.cut(RAW / clip.source_file, float(clip.start_s), float(clip.end_s), out)
        log[clip.clip_id] = wanted
        data.save_cut_log(cfg, log)
    print(f"{len(todo)} clips cut, {len(df) - len(todo)} already up to date")
    if todo:
        print("Now run 'features'.")


def cmd_agreement(cfg, args):
    n, same, kappa, diff = data.agreement(data.read(cfg))
    print(f"{n} clips labelled by both. Same label: {same:.0%}. Cohen's kappa: {kappa:.2f}")
    if len(diff):
        print("\nDiscuss these:\n" + diff[["clip_id", "context", "context_2"]].to_string(index=False))


def cmd_features(cfg, args):
    print("Saved", features.build(data.usable(_checked_table(cfg), cfg), cfg))


def cmd_evaluate(cfg, args):
    df = data.usable(_checked_table(cfg), cfg)
    if problem := _too_small(df):
        raise SystemExit(problem)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    lines, numbers, tables = report.header(run_id, cfg), {}, {}
    tests = {"all contexts": df}
    if (df["context"] == "rest").any():      # rest is nearly silent, so it can be an easy shortcut
        tests["without rest"] = df[df["context"] != "rest"].reset_index(drop=True)
    for title, part in tests.items():
        if problem := _too_small(part):
            lines += ["", f"## {title.capitalize()}: not done", "", problem]
            continue
        audio, video, y, dogs, labels = _inputs(part, cfg)
        P = models.leave_one_dog_out(audio, video, y, dogs, labels, cfg)
        text, numbers[title] = report.section(title, y, P, dogs, labels, cfg)
        lines += text
        tables[title] = report.predictions(part, P, labels)
    folder = cfg["runs_dir"] / run_id
    report.save(folder, lines, numbers, tables, cfg)
    print("\n".join(lines))
    print("\nSaved in", folder)


def cmd_train(cfg, args):
    """Train on every dog, for the app. Its score is NOT a result; use 'evaluate' for results."""
    df = data.usable(_checked_table(cfg), cfg)
    if problem := _too_small(df):
        raise SystemExit(problem)
    audio, video, y, dogs, labels = _inputs(df, cfg)
    out = cfg["runs_dir"] / "app_model.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models.fit_all(audio, video, y, dogs, cfg), "labels": labels, "cfg": config.plain(cfg)}, out)
    print("Saved", out)


def cmd_predict(cfg, args):
    path = cfg["runs_dir"] / "app_model.joblib"
    if not path.exists():
        raise SystemExit("Run 'train' first.")
    if not Path(args.video).exists():
        raise SystemExit(f"{args.video} not found")
    print(json.dumps(predict.predict_clip(joblib.load(path), args.video), indent=2))


def cmd_demo(cfg, args):
    if not cfg.get("synthetic"):
        raise SystemExit("Use: python -m faunasense demo --config configs/demo.yaml")
    print(demo.make(cfg), "fake clips made")
    cmd_features(cfg, args)
    cmd_evaluate(cfg, args)
    cmd_train(cfg, args)


COMMANDS = {
    "demo": (cmd_demo, "test everything on fake clips"),
    "check": (cmd_check, "check clips.csv"),
    "cut": (cmd_cut, "cut clips from data/raw"),
    "agreement": (cmd_agreement, "compare the two students' labels"),
    "features": (cmd_features, "turn clips into numbers"),
    "evaluate": (cmd_evaluate, "test on unseen dogs"),
    "train": (cmd_train, "train the model used by the app"),
    "predict": (cmd_predict, "try one video"),
}


def main():
    parser = argparse.ArgumentParser(prog="faunasense")
    commands = parser.add_subparsers(dest="command", required=True)
    parsers = {}
    for name, (_, help_) in COMMANDS.items():
        parsers[name] = commands.add_parser(name, help=help_)
        parsers[name].add_argument("--config", default=f"configs/{'demo' if name == 'demo' else 'default'}.yaml")
    parsers["check"].add_argument("--table-only", action="store_true", help="do not look for clip files")
    parsers["cut"].add_argument("--force", action="store_true", help="cut every clip again")
    parsers["predict"].add_argument("video")
    args = parser.parse_args()
    try:
        COMMANDS[args.command][0](config.load(args.config), args)
    except (RuntimeError, FileNotFoundError) as error:      # a bad video or a missing file, not a fault in the code
        raise SystemExit(f"Stopped: {error}") from error


if __name__ == "__main__":
    main()
