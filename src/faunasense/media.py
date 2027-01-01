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


def seconds(path):
    """Length of a video from its header, without reading it. 0 if the file does not say."""
    cap = cv2.VideoCapture(str(path))
    frames, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return frames / fps if frames > 0 and fps > 0 else 0


def _count(path):
    """(number of frames, frames per second). Counts by stepping through, because headers can be wrong."""
    cap, n = cv2.VideoCapture(str(path)), 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    while cap.grab():
        n += 1
    cap.release()
    if n < 2 or not fps > 0:
        raise RuntimeError(f"{path} has no readable video")
    return n, fps


def _pick(path, wanted):
    """Keep only the wanted frames (RGB), so a large video does not fill the memory."""
    cap, got = cv2.VideoCapture(str(path)), {}
    need = {int(i) for i in wanted}
    for i in range(max(need) + 1):
        if not cap.grab():
            break
        if i in need:
            ok, frame = cap.retrieve()
            if ok:
                got[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    if len(got) < len(need):
        raise RuntimeError(f"{path} has damaged pictures")
    return [got[int(i)] for i in wanted]


def read_frames(path, n):
    """n frames spread evenly over the clip, RGB."""
    total, _ = _count(path)
    return _pick(path, np.linspace(0, total - 1, n).round())


def read_pairs(path, n, gap):
    """n pairs of frames spread evenly over the clip. The two frames of a pair are always `gap` seconds apart.

    The fixed gap makes movement comparable between short and long clips.
    """
    total, fps = _count(path)
    step = max(1, round(gap * fps))
    if total <= step:
        raise RuntimeError(f"{path} is too short")
    first = np.linspace(0, total - 1 - step, n).round()
    frames = _pick(path, [*first, *(first + step)])
    return list(zip(frames[:n], frames[n:]))
