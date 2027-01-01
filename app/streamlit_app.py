"""Run: streamlit run app/streamlit_app.py"""
import tempfile
from pathlib import Path

import altair as alt
import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from faunasense import data, media, wording
from faunasense.__main__ import predict_clip

REAL, FAKE = Path("runs/app_model.joblib"), Path("runs/demo/app_model.joblib")
SAMPLES = Path("data/demo")
RATE = 16000
LENGTH = f"{data.MIN_SECONDS}-{data.MAX_SECONDS} seconds"

st.set_page_config(page_title="FaunaSense", page_icon="🐕", layout="wide")
st.html("<style>[data-testid='stMainBlockContainer']{max-width:1040px;padding-top:3rem}</style>")
DARK = st.context.theme.type == "dark"
ACCENT, MUTED, INK = ("#2FB3A6", "#56636F", "#E6EBEF") if DARK else ("#0D9488", "#C5CED6", "#24323F")


@st.cache_resource(show_spinner=False)
def load_model(path, changed):
    return joblib.load(path)


@st.cache_data(show_spinner=False, max_entries=3)
def analyse(video, suffix, path, changed):
    """Everything the page needs for one video. The temporary copy is deleted straight away."""
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / f"clip{suffix}"
        file.write_bytes(video)
        result = predict_clip(load_model(path, changed), file)
        return result, media.read_audio(file, RATE), media.read_frames(file, 6)


def score_chart(scores, limit):
    rows = pd.DataFrame([{"Situation": wording.name(k), "Score": v} for k, v in scores.items()])
    rows["Best"] = rows["Score"] == rows["Score"].max()
    y = alt.Y("Situation:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=14, labelLimit=180, ticks=False, domain=False))
    x = alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title=None, axis=None)
    tip = [alt.Tooltip("Situation:N"), alt.Tooltip("Score:Q", format=".0%")]
    bars = alt.Chart(rows).mark_bar(size=20, cornerRadiusEnd=4).encode(
        y=y, x=x, tooltip=tip, color=alt.condition("datum.Best", alt.value(ACCENT), alt.value(MUTED)))
    values = alt.Chart(rows).mark_text(align="left", dx=6, fontSize=14, color=INK).encode(
        y=y, x=x, text=alt.Text("Score:Q", format=".0%"))
    line = alt.Chart(pd.DataFrame({"limit": [limit]}))
    rule = line.mark_rule(strokeDash=[4, 4], strokeWidth=1.5, color=INK, opacity=0.6).encode(x="limit:Q")
    note = line.mark_text(align="center", baseline="bottom", fontSize=12, color=INK, opacity=0.8).encode(
        x="limit:Q", y=alt.value(-5), text=alt.value(f"needed to answer: {limit:.0%}"))
    return (bars + values + rule + note).properties(height=42 * len(rows), padding={"top": 24, "right": 10})


def loudness_chart(sound):
    loud = librosa.feature.rms(y=sound, frame_length=2048, hop_length=512)[0]
    rows = pd.DataFrame({"Seconds": np.arange(len(loud)) * 512 / RATE, "Loudness": loud / max(loud.max(), 1e-6)})
    return alt.Chart(rows).mark_area(color=ACCENT, opacity=0.35, line={"color": ACCENT, "strokeWidth": 2}).encode(
        x=alt.X("Seconds:Q", axis=alt.Axis(grid=False, tickCount=6)),
        y=alt.Y("Loudness:Q", axis=alt.Axis(grid=False, labels=False, ticks=False), title="quiet to loud"),
        tooltip=[alt.Tooltip("Seconds:Q", format=".1f"), alt.Tooltip("Loudness:Q", format=".0%")]).properties(height=180)


def spectrogram(sound):
    fig, ax = plt.subplots(figsize=(9, 2.8))
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=sound, sr=RATE), ref=np.max)
    librosa.display.specshow(mel, sr=RATE, x_axis="time", y_axis="mel", ax=ax, cmap="Blues")
    ax.set(xlabel="Seconds", ylabel="Pitch (Hz)")
    fig.tight_layout()
    return fig


# ---- top of the page ----
st.title("FaunaSense")
st.markdown("#### What is this dog doing? Find out from its sound and movement.")
st.caption("A research estimate. It does not translate barks, read emotions or diagnose illness.")

path = REAL if REAL.exists() else FAKE
if not path.exists():
    st.warning("**The app has no model yet.** To try it with made-up clips, run this in your terminal, "
               "then refresh this page:", icon=":material/build:")
    st.code("python -m faunasense demo", language="bash")
    st.stop()
is_demo, changed = path == FAKE, path.stat().st_mtime
model = load_model(path, changed)
if "motion_gap_s" not in model["cfg"]:
    st.warning("**This model was made by an older version of the project.** Make it again, then refresh this page:",
               icon=":material/update:")
    st.code("python -m faunasense demo" if is_demo else "python -m faunasense features\npython -m faunasense train",
            language="bash")
    st.stop()
if is_demo:
    st.warning("**Practice mode.** This model learned from made-up clips, so its answers mean nothing yet.",
               icon=":material/science:")

# ---- choose a video ----
video, suffix = None, ".mp4"
choice = "Upload my video"
if is_demo and (SAMPLES / "clips.csv").exists():
    choice = st.radio("Choose a video", ["Upload my video", "Try a made-up sample"], horizontal=True)
if choice == "Upload my video":
    up = st.file_uploader(f"Dog video, {LENGTH} long, with sound", type=["mp4", "mov", "avi", "mkv"])
    if up:
        video, suffix = up.getvalue(), Path(up.name).suffix.lower()
else:
    table = pd.read_csv(SAMPLES / "clips.csv").drop_duplicates("context").set_index("context")["clip_id"]
    kind = st.selectbox("Which sample?", list(table.index), index=None, format_func=wording.name,
                        placeholder="Choose a situation")
    if kind:
        video = (SAMPLES / "clips" / f"{table[kind]}.mp4").read_bytes()

if video is None:
    for column, icon, title, text in zip(
            st.columns(3), ("videocam", "graphic_eq", "fact_check"), ("1. Choose a video", "2. Wait a moment", "3. Read the answer"),
            (f"One dog, {LENGTH}, with sound.", "The system studies the sound and the movement.",
             "You see the most likely situation, and why.")):
        with column.container(border=True, height="stretch"):
            st.markdown(f":material/{icon}: **{title}**")
            st.write(text)
    with st.expander("Tips for a good video", icon=":material/lightbulb:"):
        st.markdown("- Keep the phone still, 2-4 metres from the dog.\n- Show one dog, and keep it in the picture.\n"
                    "- Avoid music and talking.\n- Film normal life. Never scare or tease the dog to get a reaction.")
    st.caption(":material/lock: When you run the app on your own computer, the video stays there and is not saved.")
    st.stop()

# ---- analyse ----
try:
    with st.spinner("Listening and watching... this takes a few seconds."):
        result, sound, frames = analyse(video, suffix, path, changed)
except RuntimeError as error:
    problem, fix = wording.explain_problem(error)
    st.error(f"**{problem}** {fix}", icon=":material/error:")
    with st.expander("Technical details"):
        st.code(str(error), language=None)
    st.stop()

# ---- the answer ----
limit, final = model["cfg"]["abstain_below"], result["scores"][model["cfg"]["primary_fusion"]]
best, score = wording.top(final)
answered = result["label"] != "insufficient evidence"
left, right = st.columns(2, gap="large", vertical_alignment="center")
left.video(video)
with right:
    if answered:
        st.caption("MOST LIKELY SITUATION")
        st.header(wording.name(best), anchor=False)
        st.write(wording.meaning(best))
    else:
        st.caption("RESULT")
        st.header("Not enough evidence", anchor=False)
        st.write(f"The closest match was {wording.name(best)}, but its score is too low to give an answer. "
                 "Try a clearer video.")
    st.metric("Score", f"{result['confidence']:.0%}", border=True,
              help="How strongly the system leans to this situation. 70% does not mean it is right 70% of the time.")
    st.caption(f"The system answers only when the score is {limit:.0%} or more.")

st.divider()
st.subheader("Why this answer?" if answered else "Why no answer?", anchor=False)
st.markdown(wording.compare_signals(result["scores"]))
for column, icon, title, scores in zip(st.columns(3), ("graphic_eq", "directions_run", "join_inner"),
                                       ("Sound only", "Movement only", "Both together"),
                                       (result["scores"]["audio"], result["scores"]["video"], final)):
    label, value = wording.top(scores)
    with column.container(border=True):
        st.markdown(f":material/{icon}: {title}")
        st.markdown(f"**{wording.name(label)}** · {value:.0%}")

st.markdown("**Scores for every situation, both together**")
st.altair_chart(score_chart(final, limit), width="stretch")
with st.expander("All scores in a table", icon=":material/table:"):
    names = {"audio": "Sound only", "video": "Movement only", model["cfg"]["primary_fusion"]: "Both together"}
    shown = pd.DataFrame(result["scores"]).rename(index=wording.name, columns=names)
    st.dataframe(shown.style.format("{:.0%}"), width="stretch")

st.subheader("What the system saw and heard", anchor=False)
pictures, audio = st.tabs(["Pictures", "Sound"])
with pictures:
    st.caption("Six moments from the video, in order.")
    st.image(frames, width=145)
with audio:
    st.caption("How loud the video is from start to end. Barks show up as sharp peaks.")
    st.altair_chart(loudness_chart(sound), width="stretch")
    with st.expander("Show the detailed sound picture (spectrogram)", icon=":material/equalizer:"):
        st.caption("Darker means louder. Higher up means a higher pitch.")
        st.pyplot(spectrogram(sound))
