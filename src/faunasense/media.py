"""Cut clips and read audio or frames. Uses the free ffmpeg that ships with imageio-ffmpeg."""
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import soundfile as sf


def ffmpeg(*args):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *map(str, args)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"ffmpeg failed: {done.stderr.strip()[-400:]}")


def cut(source, start, end, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # -map_metadata -1 removes GPS and phone details from the clip.
    ffmpeg("-ss", start, "-i", source, "-t", end - start, "-map_metadata", "-1",
           "-vf", "scale=-2:480", "-r", "25", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-ar", "44100", "-ac", "1", out)


def read_audio(path, sample_rate):
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        ffmpeg("-i", path, "-vn", "-ac", "1", "-ar", sample_rate, wav)
        y, _ = sf.read(wav, dtype="float32")
    if len(y) == 0:
        raise RuntimeError(f"{path} has no audio")
    return y


def read_frames(path, n):
    """n frames spread evenly over the clip, RGB."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < 2:
        raise RuntimeError(f"{path} has no readable video")
    keep = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return [frames[i] for i in keep]
