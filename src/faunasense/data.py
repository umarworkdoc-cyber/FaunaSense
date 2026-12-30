"""Read and check the clip table."""
import re

import pandas as pd

COLUMNS = ["clip_id", "dog_id", "session_id", "source_file", "start_s", "end_s", "context", "context_2",
           "location_id", "recorded_on", "device", "consent_ref", "quality", "notes"]
REQUIRED = ["clip_id", "dog_id", "session_id", "source_file", "start_s", "end_s", "context",
            "location_id", "consent_ref", "quality"]


def read(cfg):
    df = pd.read_csv(cfg["metadata"], dtype=str, keep_default_na=False)
    return df.apply(lambda s: s.str.strip())


def usable(df, cfg):
    """Rows for training: a real label and not poor quality."""
    keep = df["context"].isin(cfg["labels"]) & (df["quality"] != "poor")
    return df[keep].reset_index(drop=True)


def check(df, cfg, need_clips=True):
    """Return (errors, warnings). Errors must be fixed before training."""
    errors, warnings = [], []
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {', '.join(missing)}"], []
    if df.empty:
        return ["clips.csv has no rows yet"], []

    for col in REQUIRED:
        bad = df.loc[df[col] == "", "clip_id"].tolist()
        if bad:
            errors.append(f"{col} is empty for {len(bad)} clips: {bad[:5]}")
    dup = df.loc[df["clip_id"].duplicated(), "clip_id"].tolist()
    if dup:
        errors.append(f"repeated clip_id: {dup[:5]}")
    bad = [d for d in df["dog_id"].unique() if not re.fullmatch(r"D\d{2,3}", d)]
    if bad:
        errors.append(f"dog_id must look like D01, never a real name: {bad[:5]}")
    for col in ("context", "context_2"):
        allowed = set(cfg["labels"]) | {"unclear"} | ({""} if col == "context_2" else set())
        bad = sorted(set(df[col]) - allowed)
        if bad:
            errors.append(f"unknown {col}: {bad}")
    bad = sorted(set(df["quality"]) - {"good", "fair", "poor", ""})
    if bad:
        errors.append(f"quality must be good, fair or poor, not {bad}")
    start, end = pd.to_numeric(df["start_s"], errors="coerce"), pd.to_numeric(df["end_s"], errors="coerce")
    length = end - start
    bad = df.loc[~(length > 0), "clip_id"].tolist()
    if bad:
        errors.append(f"end_s must be after start_s: {bad[:5]}")
    odd = df.loc[(length > 0) & ((length < 2) | (length > 15)), "clip_id"].tolist()
    if odd:
        warnings.append(f"{len(odd)} clips are shorter than 2 s or longer than 15 s")
    for session, g in df.assign(s=start, e=end).sort_values("s").groupby("source_file"):
        if (g["s"].iloc[1:].to_numpy() < g["e"].iloc[:-1].to_numpy()).any():
            errors.append(f"overlapping clips in {session}")
    many = df.groupby("source_file")["dog_id"].nunique()
    if (many > 1).any():
        errors.append(f"one video lists several dogs, which can leak between folds: {many[many > 1].index[0]}")
    if need_clips:
        gone = [c for c in df["clip_id"] if not (cfg["clips_dir"] / f"{c}.mp4").exists()]
        if gone:
            errors.append(f"{len(gone)} clip files not found: {gone[:5]}. Run 'cut'.")

    good = usable(df, cfg)
    for label in cfg["labels"]:
        n = good.loc[good["context"] == label, "dog_id"].nunique()
        if n < cfg["min_dogs_per_label"]:
            warnings.append(f"'{label}' has only {n} dogs; aim for at least {cfg['min_dogs_per_label']}")
    if len(good):
        per_place = good.groupby("location_id")["context"].nunique()
        if (per_place == 1).mean() > 0.5:
            warnings.append("most locations have only one context: the model may learn the place, not the dog")
        per_dog = good.groupby("dog_id")["context"].nunique()
        if (per_dog == 1).mean() > 0.5:
            warnings.append("most dogs have only one context: the model may learn the dog, not the behaviour")
        share = good["dog_id"].value_counts(normalize=True)
        if share.iloc[0] > 0.3:
            warnings.append(f"{share.index[0]} supplies {share.iloc[0]:.0%} of all clips")
    return errors, warnings


def agreement(df):
    """Cohen's kappa for clips both students labelled."""
    from sklearn.metrics import cohen_kappa_score
    both = df[(df["context"] != "") & (df["context_2"] != "")]
    if len(both) < 2:
        raise SystemExit("Fill context_2 (the second student's label) for some clips first.")
    same = (both["context"] == both["context_2"]).mean()
    return len(both), same, cohen_kappa_score(both["context"], both["context_2"]), both[both["context"] != both["context_2"]]
