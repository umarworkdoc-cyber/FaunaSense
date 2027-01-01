"""Read and check the clip table."""
import json
import re

import pandas as pd

COLUMNS = ["clip_id", "dog_id", "session_id", "source_file", "start_s", "end_s", "context", "context_2",
           "location_id", "recorded_on", "device", "consent_ref", "quality", "notes"]
REQUIRED = ["clip_id", "dog_id", "session_id", "source_file", "start_s", "end_s", "context",
            "location_id", "consent_ref", "quality"]
MIN_SECONDS, MAX_SECONDS = 2, 15      # clip length in docs/LABEL_GUIDE.md


def read(cfg):
    """The clip table as text. Blank rows, which Excel often leaves at the end, are skipped."""
    if not cfg["metadata"].exists():
        raise SystemExit(f"{cfg['metadata'].as_posix()} not found. Open the terminal inside the project folder.")
    try:
        df = pd.read_csv(cfg["metadata"], dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise SystemExit(f"{cfg['metadata'].as_posix()} cannot be read. In Excel, save it as 'CSV UTF-8'.") from None
    df = df.apply(lambda s: s.str.strip())
    return df[(df != "").any(axis=1)].reset_index(drop=True)


def usable(df, cfg):
    """Rows for training: a real label and not poor quality."""
    keep = df["context"].isin(cfg["labels"]) & (df["quality"] != "poor")
    return df[keep].reset_index(drop=True)


def sources(df):
    """Which part of which video each clip comes from, e.g. 'D01_S01_01.mp4 12.500-18.000'."""
    start, end = (pd.to_numeric(df[c], errors="coerce").map("{:.3f}".format) for c in ("start_s", "end_s"))
    return df["source_file"] + " " + start + "-" + end


def cut_log(cfg):
    """{clip_id: source} for the clip files that exist now. 'cut' writes it, so a changed time is noticed."""
    path = cfg["clips_dir"] / "cut_log.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_cut_log(cfg, log):
    (cfg["clips_dir"] / "cut_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


def check(df, cfg, need_clips=True):
    """Return (errors, warnings). Errors must be fixed before training."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {', '.join(missing)}"], []
    if df.empty:
        return ["clips.csv has no rows yet"], []
    time_errors, warnings = _times(df)
    errors = _value_errors(df, cfg) + time_errors + _shared_video_errors(df)
    if need_clips:
        errors += _clip_file_errors(df, cfg)
    return errors, warnings + _balance_warnings(usable(df, cfg), cfg)


def _value_errors(df, cfg):
    """Empty cells, repeated ids and words that are not allowed."""
    errors = []
    for col in REQUIRED:
        bad = df.loc[df[col] == "", "clip_id"].tolist()
        if bad:
            errors.append(f"{col} is empty for {len(bad)} clips: {bad[:5]}")
    repeated = df.loc[df["clip_id"].duplicated() & (df["clip_id"] != ""), "clip_id"].tolist()
    if repeated:
        errors.append(f"repeated clip_id: {repeated[:5]}")
    bad = [d for d in df["dog_id"].unique() if d and not re.fullmatch(r"D\d{2,3}", d)]
    if bad:
        errors.append(f"dog_id must look like D01, never a real name: {bad[:5]}")
    for col in ("context", "context_2"):
        bad = sorted(set(df[col]) - set(cfg["labels"]) - {"unclear", ""})
        if bad:
            errors.append(f"unknown {col}: {bad}")
    bad = sorted(set(df["quality"]) - {"good", "fair", "poor", ""})
    if bad:
        errors.append(f"quality must be good, fair or poor, not {bad}")
    return errors


def _times(df):
    """(errors, warnings) about start and end times."""
    errors, warnings = [], []
    start, end = (pd.to_numeric(df[c], errors="coerce") for c in ("start_s", "end_s"))
    length = end - start
    bad = df.loc[~(length > 0), "clip_id"].tolist()
    if bad:
        errors.append(f"end_s must be after start_s: {bad[:5]}")
    odd = ((length > 0) & ~length.between(MIN_SECONDS, MAX_SECONDS)).sum()
    if odd:
        warnings.append(f"{odd} clips are shorter than {MIN_SECONDS} s or longer than {MAX_SECONDS} s")
    for video, clips in df.assign(start=start, end=end).sort_values("start").groupby("source_file"):
        if (clips["start"].iloc[1:].to_numpy() < clips["end"].iloc[:-1].to_numpy()).any():
            errors.append(f"overlapping clips in {video}")
    return errors, warnings


def _shared_video_errors(df):
    dogs = df.groupby("source_file")["dog_id"].nunique()
    shared = dogs[dogs > 1].index.tolist()
    return [f"one video lists several dogs, which can leak between folds: {shared[:5]}"] if shared else []


def _clip_file_errors(df, cfg):
    """Clips that were never cut, or were cut with times that have changed since."""
    errors, log = [], cut_log(cfg)
    there = [(cfg["clips_dir"] / f"{c}.mp4").exists() for c in df["clip_id"]]
    gone = [c for c, ok in zip(df["clip_id"], there) if not ok]
    old = [c for c, ok, source in zip(df["clip_id"], there, sources(df)) if ok and log.get(c) != source]
    if gone:
        errors.append(f"{len(gone)} clip files not found: {gone[:5]}. Run 'cut'.")
    if old:
        errors.append(f"{len(old)} clip files do not match the times in clips.csv: {old[:5]}. "
                      "Run 'cut', then 'features'.")
    return errors


def _balance_warnings(good, cfg):
    """Signs that the model could learn the place or the dog instead of the behaviour."""
    warnings = []
    for label in cfg["labels"]:
        n = good.loc[good["context"] == label, "dog_id"].nunique()
        if n < cfg["min_dogs_per_label"]:
            warnings.append(f"'{label}' has only {n} dogs; aim for at least {cfg['min_dogs_per_label']}")
    if good.empty:
        return warnings
    if (good.groupby("location_id")["context"].nunique() == 1).mean() > 0.5:
        warnings.append("most locations have only one context: the model may learn the place, not the dog")
    if (good.groupby("dog_id")["context"].nunique() == 1).mean() > 0.5:
        warnings.append("most dogs have only one context: the model may learn the dog, not the behaviour")
    share = good["dog_id"].value_counts(normalize=True)
    if share.iloc[0] > 0.3:
        warnings.append(f"{share.index[0]} supplies {share.iloc[0]:.0%} of all clips")
    return warnings


def agreement(df):
    """Cohen's kappa for clips both students labelled."""
    from sklearn.metrics import cohen_kappa_score
    both = df[(df["context"] != "") & (df["context_2"] != "")]
    if len(both) < 2:
        raise SystemExit("Fill context_2 (the second student's label) for some clips first.")
    same = (both["context"] == both["context_2"]).mean()
    return len(both), same, cohen_kappa_score(both["context"], both["context_2"]), both[both["context"] != both["context_2"]]
