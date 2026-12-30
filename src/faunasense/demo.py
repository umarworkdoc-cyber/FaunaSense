"""Make small FAKE clips so the whole pipeline can be tested before any dog is recorded."""
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import soundfile as sf

from . import data, media

SOUND = {"play": (700, 5), "alert": (420, 3), "attention": (900, 1), "food": (900, 2), "rest": (0, 0)}
MOVE = {"play": 26, "alert": 5, "attention": 12, "food": 14, "rest": 0}


def make(cfg, dogs=6, per_label=3, seconds=2):
    rng = np.random.default_rng(cfg["seed"])
    rows, n = [], 0
    for d in range(1, dogs + 1):
        pitch, energy = rng.uniform(0.75, 1.3), rng.uniform(0.7, 1.4)
        for label in cfg["labels"]:
            for k in range(per_label):
                n += 1
                clip = f"C{n:04d}"
                _clip(cfg["clips_dir"] / f"{clip}.mp4", label, pitch, energy, seconds, rng)
                rows.append(dict(clip_id=clip, dog_id=f"D{d:02d}", session_id=f"S{d:02d}", source_file=f"fake_{n}.mp4",
                                 start_s=0, end_s=seconds, context=label, context_2=label if n % 7 else "unclear",
                                 location_id=f"L{(d + k) % 3 + 1}", recorded_on="2000-01-01", device="synthetic",
                                 consent_ref="SYNTHETIC", quality="good", notes="fake demo clip"))
    cfg["metadata"].parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=data.COLUMNS)
    df.to_csv(cfg["metadata"], index=False)
    data.save_cut_log(cfg, dict(zip(df["clip_id"], data.sources(df))))
    return len(rows)


def _clip(out, label, pitch, energy, seconds, rng, sr=16000, fps=12):
    t = np.arange(int(seconds * sr)) / sr
    f, rate = SOUND[label]
    y = rng.normal(0, 0.02, len(t))
    if f:
        f, rate = f * pitch * rng.uniform(0.85, 1.15), rate * rng.uniform(0.7, 1.4)
        y += 0.4 * np.sign(np.sin(2 * np.pi * f * t)) * (np.sin(2 * np.pi * rate * t) > 0.4)
    background = cv2.resize(rng.integers(60, 200, (12, 16, 3), dtype=np.uint8), (320, 240))
    x, z = 160.0, 120.0
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sf.write(tmp / "a.wav", y.astype("float32"), sr)
        for i in range(int(seconds * fps)):
            step = MOVE[label] * energy * rng.uniform(0.4, 1.6)
            a = rng.uniform(0, 2 * np.pi)
            x, z = np.clip(x + step * np.cos(a), 40, 280), np.clip(z + step * np.sin(a), 40, 200)
            frame = background.copy()
            cv2.ellipse(frame, (int(x), int(z)), (34, 20), 0, 0, 360, (40, 70, 130), -1)
            cv2.imwrite(str(tmp / f"{i:03d}.png"), frame)
        media.ffmpeg("-framerate", fps, "-i", tmp / "%03d.png", "-i", tmp / "a.wav", "-shortest",
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", out)
