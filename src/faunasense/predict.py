"""Use a trained model on one new video. The app and the 'predict' command share this."""
import tempfile
from pathlib import Path

from . import data, features, media, models


def predict_clip(bundle, path):
    """{'label', 'confidence', 'scores'} for one video. RuntimeError if the video cannot be used."""
    cfg, labels = bundle["cfg"], bundle["labels"]
    length = media.seconds(path)
    if round(length) > data.MAX_SECONDS:
        raise RuntimeError(f"it is {length:.0f} seconds long")
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "clip.mp4"
        media.cut(path, 0, data.MAX_SECONDS, clip)       # same size and frame rate as the training clips
        audio, video = features.clip_features(clip, cfg)
    P = models.predict_all(bundle["models"], audio[None], video[None], labels)
    final = P[cfg["primary_fusion"]][0]
    sure = final.max() >= cfg["abstain_below"]
    return {"label": labels[int(final.argmax())] if sure else "insufficient evidence",
            "confidence": float(final.max()),
            "scores": {system: dict(zip(labels, P[system][0].round(3).tolist()))
                       for system in ("audio", "video", cfg["primary_fusion"])}}
