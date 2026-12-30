"""Commands. Run: python -m faunasense <command> [--config configs/default.yaml]"""
import argparse
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config, data, demo, features, media, models


def cmd_check(cfg, args):
    errors, warnings = data.check(data.read(cfg), cfg, need_clips=not args.table_only)
    for e in errors:
        print("ERROR  ", e)
    for w in warnings:
        print("WARNING", w)
    df = data.read(cfg)
    if len(df) and not errors:
        good = data.usable(df, cfg)
        print(f"\n{len(good)} usable clips from {good['dog_id'].nunique()} dogs")
        print(pd.crosstab(good["dog_id"], good["context"]).to_string())
    print("\nRESULT:", "fix the errors first" if errors else "OK")
    raise SystemExit(1 if errors else 0)


def _must_pass(cfg, need_clips=True):
    df = data.read(cfg)
    errors, warnings = data.check(df, cfg, need_clips)
    if errors:
        raise SystemExit("Data check failed:\n- " + "\n- ".join(errors))
    for w in warnings:
        print("WARNING", w)
    return df


def cmd_cut(cfg, args):
    df, made = _must_pass(cfg, need_clips=False), 0
    log = data.cut_log(cfg)
    for r, wanted in zip(df.itertuples(), data.sources(df)):
        out = cfg["clips_dir"] / f"{r.clip_id}.mp4"
        if out.exists() and log.get(r.clip_id) == wanted and not args.force:
            continue
        source = Path("data/raw") / r.source_file
        if not source.exists():
            raise SystemExit(f"{source} not found (needed for {r.clip_id})")
        media.cut(source, float(r.start_s), float(r.end_s), out)
        log[r.clip_id] = wanted
        data.save_cut_log(cfg, log)
        made += 1
    print(f"{made} clips cut, {len(df) - made} already up to date")
    if made:
        print("Now run 'features'.")


def cmd_features(cfg, args):
    print("Saved", features.build(data.usable(_must_pass(cfg), cfg), cfg))


def cmd_agreement(cfg, args):
    n, same, kappa, diff = data.agreement(data.read(cfg))
    print(f"{n} clips labelled by both. Same label: {same:.0%}. Cohen's kappa: {kappa:.2f}")
    if len(diff):
        print("\nDiscuss these:\n" + diff[["clip_id", "context", "context_2"]].to_string(index=False))


def _load(cfg, drop=()):
    df = data.usable(_must_pass(cfg), cfg)
    df = df[~df["context"].isin(drop)].reset_index(drop=True)
    A, V = features.load(df, cfg)
    labels = [c for c in cfg["labels"] if c in set(df["context"])]
    if df["dog_id"].nunique() < 3 or len(labels) < 2:
        raise SystemExit("Need at least 3 dogs and 2 contexts to run a fair test.")
    return df, A, V, df["context"].to_numpy(dtype=object), df["dog_id"].to_numpy(dtype=object), labels


def cmd_evaluate(cfg, args):
    tests = [("all contexts", ())]
    if "rest" in cfg["labels"]:
        tests.append(("without rest", ("rest",)))      # rest is nearly silent, so it can be an easy shortcut
    run = cfg["runs_dir"] / datetime.now().strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    text = [f"# Results {run.name}", "",
            f"Features: audio={cfg['audio_features']}, video={cfg['video_features']}. "
            f"Main fusion (chosen beforehand): {cfg['primary_fusion']}. Code version: {git.stdout.strip() or 'not committed'}."]
    if cfg.get("synthetic"):
        text += ["", "**SYNTHETIC DEMO DATA. These numbers mean nothing and must never go in the report.**"]
    saved = {}
    for title, drop in tests:
        df, A, V, y, dogs, labels = _load(cfg, drop)
        P = models.leave_one_dog_out(A, V, y, dogs, labels, cfg)
        rows, gain = models.summary(y, P, dogs, labels, cfg), models.compare(y, P, dogs, labels, cfg)
        report, cm = models.details(y, P[cfg["primary_fusion"]], labels)
        text += ["", f"## {title.capitalize()}: {len(y)} clips, {len(set(dogs))} dogs, leave-one-dog-out", "",
                 "| System | Macro-F1 | Balanced acc. | Worst dog F1 | Best dog F1 | Answered | Accuracy when answered |",
                 "|---|---|---|---|---|---|---|"]
        for s, r in rows.items():
            acc = "-" if r["accuracy_when_answered"] is None else f"{r['accuracy_when_answered']:.3f}"
            text.append(f"| {s} | {r['macro_f1']:.3f} | {r['balanced_accuracy']:.3f} | {r['per_dog_f1_min']:.3f} | "
                        f"{r['per_dog_f1_max']:.3f} | {r['answered']:.0%} | {acc} |")
        text += ["", f"Fusion minus best single system: {gain['gain']:+.3f} "
                     f"(95% interval {gain['low']:+.3f} to {gain['high']:+.3f}). "
                     f"H1 {'is supported' if gain['supported'] else 'is NOT supported'} here.",
                 "", "```", report.rstrip(), "", "Confusion matrix (rows = true, columns = predicted)",
                 pd.DataFrame(cm, index=labels, columns=labels).to_string(), "```"]
        saved[title] = {"systems": rows, "h1": gain}
        pred = df[["clip_id", "dog_id", "location_id", "context"]].copy()
        for s, p in P.items():
            pred[s], pred[f"{s}_confidence"] = np.array(labels)[p.argmax(1)], p.max(1).round(3)
        pred.to_csv(run / f"predictions_{title.replace(' ', '_')}.csv", index=False)
    (run / "results.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    (run / "results.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    (run / "config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    print("\n".join(text))
    print("\nSaved in", run)


def cmd_train(cfg, args):
    """Train on every dog, for the app. Its score is NOT a result; use 'evaluate' for results."""
    df, A, V, y, dogs, labels = _load(cfg)
    out = cfg["runs_dir"] / "app_model.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models.fit_all(A, V, y, dogs, cfg), "labels": labels, "cfg": cfg}, out)
    print("Saved", out)


def predict_clip(bundle, path):
    cfg, labels = bundle["cfg"], bundle["labels"]
    length = media.seconds(path)
    if round(length) > data.MAX_SECONDS:
        raise RuntimeError(f"it is {length:.0f} seconds long")
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "clip.mp4"
        media.cut(path, 0, data.MAX_SECONDS, clip)       # same size and frame rate as the training clips
        a, v = features.clip_features(clip, cfg)
    P = models.predict_all(bundle["models"], a[None], v[None], labels)
    p = P[cfg["primary_fusion"]][0]
    return {"label": labels[int(p.argmax())] if p.max() >= cfg["abstain_below"] else "insufficient evidence",
            "confidence": float(p.max()), "scores": {s: dict(zip(labels, P[s][0].round(3).tolist()))
                                                     for s in ("audio", "video", cfg["primary_fusion"])}}


def cmd_predict(cfg, args):
    path = cfg["runs_dir"] / "app_model.joblib"
    if not path.exists():
        raise SystemExit("Run 'train' first.")
    print(json.dumps(predict_clip(joblib.load(path), args.video), indent=2))


def cmd_demo(cfg, args):
    if not cfg.get("synthetic"):
        raise SystemExit("Use: python -m faunasense demo --config configs/demo.yaml")
    print(demo.make(cfg), "fake clips made")
    cmd_features(cfg, args)
    cmd_evaluate(cfg, args)
    cmd_train(cfg, args)


def main():
    p = argparse.ArgumentParser(prog="faunasense")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, help_ in [("demo", "test everything on fake clips"), ("check", "check clips.csv"),
                        ("cut", "cut clips from data/raw"), ("agreement", "compare the two students' labels"),
                        ("features", "turn clips into numbers"), ("evaluate", "test on unseen dogs"),
                        ("train", "train the model used by the app"), ("predict", "try one video")]:
        s = sub.add_parser(name, help=help_)
        s.add_argument("--config", default="configs/demo.yaml" if name == "demo" else "configs/default.yaml")
        if name == "check":
            s.add_argument("--table-only", action="store_true", help="do not look for clip files")
        if name == "cut":
            s.add_argument("--force", action="store_true")
        if name == "predict":
            s.add_argument("video")
    args = p.parse_args()
    globals()[f"cmd_{args.cmd}"](config.load(args.config), args)


if __name__ == "__main__":
    main()
