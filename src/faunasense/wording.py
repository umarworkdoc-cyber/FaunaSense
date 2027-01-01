"""Plain words for the app: what each label means, and what to do when a video does not work."""
from . import data

# Same meaning as docs/LABEL_GUIDE.md. These describe the situation, never a feeling.
SITUATIONS = {
    "play": ("Play", "It looks like play: chasing, bouncing or tugging."),
    "alert": ("Alert", "The dog seems to be reacting to something, such as a sound or a visitor."),
    "attention": ("Seeking attention", "The dog seems to be approaching or calling to a person."),
    "food": ("Feeding time", "It looks like normal feeding time."),
    "rest": ("Rest", "The dog looks calm, lying or sitting."),
}


def name(label):
    return SITUATIONS.get(label, (label.capitalize(), ""))[0]


def meaning(label):
    return SITUATIONS.get(label, ("", ""))[1]


def top(scores):
    """(label, score) with the highest score."""
    label = max(scores, key=scores.get)
    return label, scores[label]


def compare_signals(scores):
    """One sentence on whether sound and movement point to the same situation."""
    sound, movement = top(scores["audio"])[0], top(scores["video"])[0]
    if sound == movement:
        return f"Sound and movement both point to **{name(sound)}**."
    return (f"They disagree: sound points to **{name(sound)}**, movement points to **{name(movement)}**. "
            "The final answer combines both.")


def explain_problem(error):
    """(what is wrong, what to do) for a video that cannot be used."""
    text = str(error)
    if "seconds long" in text:
        return (f"This video is too long: {text}.",
                f"Trim it on your phone to {data.MIN_SECONDS}-{data.MAX_SECONDS} seconds and upload it again.")
    if "does not contain any stream" in text or "no audio" in text:
        return "This video has no sound.", "The system needs both sound and picture. Record again with the microphone on."
    if "too short" in text:
        return "This video is too short.", f"Use a video of {data.MIN_SECONDS}-{data.MAX_SECONDS} seconds."
    return "This video could not be opened.", "Try another video, or save it again as an MP4 file."
