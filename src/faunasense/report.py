"""Turn evaluation results into the files in runs/<id>/."""
import json
import subprocess

import numpy as np
import pandas as pd

from . import config, models


def code_version():
    """The saved git version, and whether the code was changed after it."""
    try:
        version = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                 capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return "unknown (git is not installed)"
    if not version:
        return "not committed"
    return f"{version}, with unsaved changes" if changed else version


def header(run_id, cfg):
    lines = [f"# Results {run_id}", "",
             f"Features: audio={cfg['audio_features']}, video={cfg['video_features']}. "
             f"Main fusion (chosen beforehand): {cfg['primary_fusion']}. Code version: {code_version()}."]
    if cfg.get("synthetic"):
        lines += ["", "**SYNTHETIC DEMO DATA. These numbers mean nothing and must never go in the report.**"]
    return lines


def section(title, y, P, dogs, labels, cfg):
    """(lines of text, numbers) for one test."""
    rows, gain = models.summary(y, P, dogs, labels, cfg), models.compare(y, P, dogs, labels, cfg)
    per_class, confusion = models.details(y, P[cfg["primary_fusion"]], labels)
    lines = ["", f"## {title.capitalize()}: {len(y)} clips, {len(set(dogs))} dogs, leave-one-dog-out", "",
             "| System | Macro-F1 | Balanced acc. | Worst dog F1 | Best dog F1 | Answered | Accuracy when answered |",
             "|---|---|---|---|---|---|---|"]
    for system, r in rows.items():
        accuracy = "-" if r["accuracy_when_answered"] is None else f"{r['accuracy_when_answered']:.3f}"
        lines.append(f"| {system} | {r['macro_f1']:.3f} | {r['balanced_accuracy']:.3f} | {r['per_dog_f1_min']:.3f} | "
                     f"{r['per_dog_f1_max']:.3f} | {r['answered']:.0%} | {accuracy} |")
    lines += ["", f"Fusion minus best single system: {gain['gain']:+.3f} "
                  f"(95% interval {gain['low']:+.3f} to {gain['high']:+.3f}). "
                  f"H1 {'is supported' if gain['supported'] else 'is NOT supported'} here.",
              "", "```", per_class.rstrip(), "", "Confusion matrix (rows = true, columns = predicted)",
              pd.DataFrame(confusion, index=labels, columns=labels).to_string(), "```"]
    return lines, {"systems": rows, "h1": gain}


def predictions(df, P, labels):
    """Every clip with what each system answered, for error analysis."""
    table = df[["clip_id", "dog_id", "location_id", "context"]].copy()
    for system, p in P.items():
        table[system], table[f"{system}_confidence"] = np.array(labels)[p.argmax(1)], p.max(1).round(3)
    return table


def save(folder, lines, numbers, tables, cfg):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "results.json").write_text(json.dumps(numbers, indent=2), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps(config.plain(cfg), indent=2), encoding="utf-8")
    for title, table in tables.items():
        table.to_csv(folder / f"predictions_{title.replace(' ', '_')}.csv", index=False)
