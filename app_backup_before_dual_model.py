
from pathlib import Path
import json
import tempfile

import joblib
import librosa
import librosa.display
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src_features import extract_features, TARGET_SR

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ Speech Emotion Recognition")
st.caption("Digital speech signal processing + SVM / Random Forest classification")

model_path = ROOT / "models" / "best_model.joblib"
meta_path = ROOT / "models" / "metadata.json"

if not model_path.exists() or not meta_path.exists():
    st.warning("Train the model first: python train.py")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(model_path)


model = load_model()
meta = json.loads(meta_path.read_text())

with st.sidebar:
    st.header("Model information")
    st.write("Selected:", meta["selected_model"])
    st.write("Train samples:", meta["train_samples"])
    st.write("Test samples:", meta["test_samples"])
    st.write("Dataset: Berlin EmoDB")

    st.info(
        "EmoDB contains acted German speech. "
        "English/Telugu predictions are exploratory "
        "until tested on labelled recordings."
    )


t1, t2, t3 = st.tabs([
    "🎧 Predict",
    "📊 Evaluation",
    "🌐 Language comparison"
])


with t1:
    audio = st.file_uploader(
        "Upload a voice recording",
        type=["wav", "flac", "mp3", "ogg"]
    )

    if audio:
        st.audio(audio)

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=Path(audio.name).suffix or ".wav"
        ) as f:
            f.write(audio.getvalue())
            path = f.name

        try:
            y, sr = librosa.load(
                path,
                sr=TARGET_SR,
                mono=True
            )

            x = extract_features(
                audio_array=y,
                sample_rate=sr
            ).reshape(1, -1)

            pred = model.predict(x)[0]

            probs = (
                model.predict_proba(x)[0]
                if hasattr(model, "predict_proba")
                else np.array([1.0])
            )

            classes = (
                model.classes_
                if hasattr(model, "classes_")
                else [pred]
            )

            ranked = sorted(
                zip(classes, probs),
                key=lambda z: z[1],
                reverse=True
            )

            a, b = st.columns(2)

            a.metric(
                "Predicted dataset label",
                str(pred).upper()
            )

            b.metric(
                "Highest class score",
                f"{max(probs) * 100:.1f}%"
            )

            st.caption(
                "Model score is not proof of a person's actual emotional state."
            )

            st.subheader("Emotion class scores")

            st.bar_chart(
                pd.DataFrame(
                    {"score": [v for _, v in ranked]},
                    index=[k for k, _ in ranked]
                )
            )

            fig, ax = plt.subplots(figsize=(10, 2.5))
            ax.plot(np.arange(len(y)) / sr, y, lw=0.5)

            ax.set(
                xlabel="Time (seconds)",
                ylabel="Amplitude",
                title="Speech waveform"
            )

            st.pyplot(fig)
            plt.close(fig)

            spec = librosa.amplitude_to_db(
                np.abs(librosa.stft(y)),
                ref=np.max
            )

            fig, ax = plt.subplots(figsize=(10, 3))

            im = librosa.display.specshow(
                spec,
                sr=sr,
                x_axis="time",
                y_axis="hz",
                ax=ax
            )

            ax.set_title("Log-amplitude spectrogram")
            fig.colorbar(im, ax=ax)

            st.pyplot(fig)
            plt.close(fig)

        except Exception as e:
            st.error(f"Could not analyse audio: {e}")


with t2:
    st.subheader("Official EmoDB speaker-disjoint test results")

    p = ROOT / "reports" / "model_comparison.csv"

    if p.exists():
        df = pd.read_csv(p)

        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )

        st.bar_chart(
            df.set_index("model")[
                [
                    "accuracy",
                    "macro_precision",
                    "macro_recall",
                    "macro_f1"
                ]
            ]
        )

        for n in ["svm", "random_forest"]:
            img = ROOT / "reports" / f"confusion_{n}.png"

            if img.exists():
                st.image(
                    str(img),
                    caption=f"{n.replace('_', ' ').title()} confusion matrix"
                )

    else:
        st.info("Run python train.py to generate metrics.")


with t3:
    st.subheader(
        "German training data vs your English/Telugu recordings"
    )

    st.write(
        "Use a labelled collection to measure cross-language performance. "
        "The model is not retrained on these clips; "
        "it is evaluated unchanged."
    )

    st.markdown("""
    Create `data/custom_audio/labels.csv` with columns
    `filepath,emotion`.

    Put WAV recordings in the same folder.

    Allowed labels:
    `anger`, `boredom`, `disgust`, `fear`,
    `happiness`, `neutral`, `sadness`.

    Then run `python evaluate_custom.py`.
    """)

    p = ROOT / "reports" / "custom_language_evaluation.csv"

    if p.exists():
        st.dataframe(
            pd.read_csv(p),
            width="stretch",
            hide_index=True
        )
