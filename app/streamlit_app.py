"""Run: streamlit run app/streamlit_app.py"""
import tempfile
from pathlib import Path

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from faunasense import data, media
from faunasense.__main__ import predict_clip

st.set_page_config(page_title="FaunaSense", page_icon="🐕")
st.title("FaunaSense")
st.write("Upload a 2-15 second video of a dog. The system estimates the situation from sound and movement.")
st.info("This is a research estimate. It does not translate barks, read emotions or diagnose illness.")

real, fake = Path("runs/app_model.joblib"), Path("runs/demo/app_model.joblib")
path = real if real.exists() else fake
if not path.exists():
    st.error("No model yet. Run: python -m faunasense train")
    st.stop()
if path == fake:
    st.warning("Demo model trained on FAKE clips. Its answers mean nothing.")

up = st.file_uploader("Dog video", type=["mp4", "mov", "avi", "mkv"])
if up:
    st.video(up)
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / ("clip" + Path(up.name).suffix.lower())
        video.write_bytes(up.getvalue())
        bundle = joblib.load(path)
        try:
            with st.spinner("Analysing..."):
                result = predict_clip(bundle, video)
                sound = media.read_audio(video, 16000)
                frames = media.read_frames(video, 4)
        except RuntimeError as e:
            st.error(f"This video cannot be used. It needs picture and sound, and a length of {data.MIN_SECONDS}-"
                     f"{data.MAX_SECONDS} seconds. Problem: {e}")
            st.stop()
    st.subheader(result["label"].capitalize())
    st.write(f"Highest score: {result['confidence']:.0%}")
    st.caption("Below the set limit the app says 'insufficient evidence' instead of guessing.")
    st.bar_chart(pd.DataFrame(result["scores"]), stack=False)
    st.write("Frames used")
    st.image(frames, width=160)
    fig, ax = plt.subplots(figsize=(8, 3))
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=sound, sr=16000))
    librosa.display.specshow(mel, sr=16000, x_axis="time", y_axis="mel", ax=ax)
    ax.set_title("Sound over time")
    st.pyplot(fig)
