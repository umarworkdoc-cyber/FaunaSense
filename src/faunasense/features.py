"""Turn each clip into two lists of numbers: one for audio, one for video.

basic : hand-made features, works on any laptop.
ast   : pretrained Audio Spectrogram Transformer (needs requirements-pretrained.txt).
pose  : dog keypoints from a YOLO model you train in Colab (models/dog-pose.pt).
"""
import json
import warnings
from functools import lru_cache
from pathlib import Path

import cv2
import librosa
import numpy as np

from . import data, media, wording


def _stats(m):
    m = np.atleast_2d(m)
    return np.concatenate([m.mean(axis=1), m.std(axis=1)])


def audio_basic(y, sr):
    if len(y) < 2048:
        y = np.pad(y, (0, 2048 - len(y)))
    rms = librosa.feature.rms(y=y)
    loud = rms[0] > max(1e-4, 0.3 * rms.max())
    bursts = int((np.diff(loud.astype(int)) == 1).sum())
    return np.concatenate([
        _stats(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)),
        _stats(librosa.feature.spectral_centroid(y=y, sr=sr)),
        _stats(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
        _stats(librosa.feature.zero_crossing_rate(y)),
        _stats(np.log(rms + 1e-6)),
        [loud.mean(), bursts / (len(y) / sr)],
    ]).astype("float32")


def video_basic(pairs):
    """How much moves, where, and in which direction. Background appearance is not used.

    pairs: from media.read_pairs, so every movement is measured over the same length of time.
    """
    rows = []
    for pair in pairs:
        a, b = (cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (160, 120)) for f in pair)
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flow -= np.median(flow, axis=(0, 1))          # reduces the effect of hand-held camera shake
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hist, _ = np.histogram(ang, bins=8, range=(0, 2 * np.pi), weights=mag)
        moving = mag > 1.0
        rows.append([mag.mean(), mag.max(), moving.mean(), np.percentile(mag, 95),
                     *(hist / (hist.sum() + 1e-6))])
    return _stats(np.array(rows).T).astype("float32")


def pose_vector(keypoints, boxes):
    """keypoints: (frames, k, 3) as x, y, confidence, NaN where no dog. boxes: (frames, 4) xyxy.

    Frames come in pairs (first, second, first, second...) with the same time between the two of a pair.
    """
    kp, bx = np.asarray(keypoints, float), np.asarray(boxes, float)
    seen = ~np.isnan(bx[:, 0])
    size = np.stack([bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]], 1)
    out = [np.array([seen.mean()])]
    k = kp.shape[1]
    if not seen.any():
        return np.zeros(1 + 6 * k + 2, dtype="float32")
    # Positions inside the dog's own box, so distance from the camera matters less.
    rel = (kp[..., :2] - bx[:, None, :2]) / np.maximum(size[:, None, :], 1)
    rel = np.where(kp[..., 2:3] > 0.3, rel, np.nan)
    speed = np.abs(rel[1::2] - rel[0::2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # a body point that is never seen has no average
        for block in (np.nanmean(rel, 0), np.nanstd(rel, 0), np.nanmean(speed, 0)):
            out.append(np.nan_to_num(block).ravel())
        ratio = size[:, 0] / np.maximum(size[:, 1], 1)
        out.append(np.nan_to_num([np.nanmean(ratio), np.nanstd(ratio)]))
    return np.concatenate(out).astype("float32")


@lru_cache(maxsize=1)
def _ast(name):
    import torch
    from transformers import ASTFeatureExtractor, ASTModel
    return ASTFeatureExtractor.from_pretrained(name), ASTModel.from_pretrained(name).eval(), torch


def audio_ast(y, sr, name):
    extractor, model, torch = _ast(name)
    with torch.no_grad():
        out = model(**extractor(y, sampling_rate=sr, return_tensors="pt"))
    return out.pooler_output[0].numpy().astype("float32")


@lru_cache(maxsize=1)
def _pose(weights):
    if not Path(weights).exists():
        raise FileNotFoundError(f"{weights} not found. Train it first with notebooks/train_dog_pose.ipynb")
    from ultralytics import YOLO
    return YOLO(weights)


def video_pose(pairs, weights):
    model = _pose(str(weights))
    k = model.model.model[-1].kpt_shape[0]
    kps, boxes = [], []
    for frame in (f for pair in pairs for f in pair):
        r = model(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), verbose=False)[0]
        if len(r.boxes) == 0:
            kps.append(np.full((k, 3), np.nan))
            boxes.append(np.full(4, np.nan))
            continue
        best = int(r.boxes.conf.argmax())
        kps.append(r.keypoints.data[best].cpu().numpy())
        boxes.append(r.boxes.xyxy[best].cpu().numpy())
    return pose_vector(kps, boxes)


def clip_features(path, cfg):
    y = media.read_audio(path, cfg["sample_rate"])
    pairs = media.read_pairs(path, cfg["frames_per_clip"], cfg["motion_gap_s"])
    audio = (audio_ast(y, cfg["sample_rate"], cfg["ast_model"]) if cfg["audio_features"] == "ast"
             else audio_basic(y, cfg["sample_rate"]))
    video = (video_pose(pairs, cfg["pose_weights"]) if cfg["video_features"] == "pose"
             else video_basic(pairs))
    return audio, video


def feature_file(cfg):
    return cfg["features_dir"] / f"{cfg['audio_features']}_{cfg['video_features']}.npz"


def _settings(cfg):
    """The settings that change the features, as text."""
    keys = ["audio_features", "video_features", "frames_per_clip", "motion_gap_s", "sample_rate"]
    keys += ["ast_model"] if cfg["audio_features"] == "ast" else []
    keys += ["pose_weights"] if cfg["video_features"] == "pose" else []
    return json.dumps({key: cfg[key] for key in keys})


def build(df, cfg):
    """Make and save the features of every clip. Stops with a list if some clips cannot be used."""
    audio, video, bad = [], [], []
    for i, clip in enumerate(df["clip_id"], 1):
        try:
            a, v = clip_features(cfg["clips_dir"] / f"{clip}.mp4", cfg)
            audio.append(a)
            video.append(v)
        except RuntimeError as error:
            bad.append(f"{clip}: {wording.explain_problem(error)[0]} ({error})")
        if i % 25 == 0 or i == len(df):
            print(f"  {i}/{len(df)} clips")
    if bad:
        raise SystemExit("These clips cannot be used:\n- " + "\n- ".join(bad) +
                         "\nFix them, or write 'poor' in their quality column in clips.csv to leave them out.")
    out = feature_file(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, clip_id=df["clip_id"].to_numpy(dtype=str), source=data.sources(df).to_numpy(dtype=str),
             settings=_settings(cfg), audio=np.array(audio), video=np.array(video))
    return out


def load(df, cfg):
    path = feature_file(cfg)
    if not path.exists():
        raise SystemExit(f"No features at {path}. Run the 'features' command first.")
    z = np.load(path)
    index = {c: i for i, c in enumerate(z["clip_id"])}
    missing = [c for c in df["clip_id"] if c not in index]
    if missing:
        raise SystemExit(f"{len(missing)} clips have no features (e.g. {missing[0]}). Run 'features' again.")
    rows = [index[c] for c in df["clip_id"]]
    if "settings" not in z or str(z["settings"]) != _settings(cfg):
        raise SystemExit("The feature settings changed after the features were made. Run 'features' again.")
    if (z["source"][rows] != data.sources(df).to_numpy(dtype=str)).any():
        raise SystemExit("Some clips changed after their features were made. Run 'features' again.")
    return z["audio"][rows], z["video"][rows]
