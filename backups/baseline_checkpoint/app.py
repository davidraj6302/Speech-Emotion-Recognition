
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
st.caption(
    "Digital Speech Signal Processing | "
    "German EmoDB and English Experimental Models"
)

GERMAN_MODEL_PATH = ROOT / "models" / "best_model.joblib"
ENGLISH_MODEL_PATH = ROOT / "models" / "english_experimental_model.joblib"
META_PATH = ROOT / "models" / "metadata.json"


@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_metadata():
    return json.loads(META_PATH.read_text(encoding="utf-8"))


# Check model availability
if not GERMAN_MODEL_PATH.exists():
    st.error("German model not found. Run: python train.py")
    st.stop()

if not META_PATH.exists():
    st.error("Model metadata not found. Run: python train.py")
    st.stop()

meta = load_metadata()

# Sidebar model selection
with st.sidebar:
    st.header("Model selection")

    available_models = ["German EmoDB"]

    if ENGLISH_MODEL_PATH.exists():
        available_models.append("English Experimental")

    selected_model = st.radio(
        "Choose a speech emotion model:",
        available_models
    )

    if selected_model == "German EmoDB":
        model_path = GERMAN_MODEL_PATH
        model = load_model(str(model_path))

        st.divider()
        st.subheader("German model information")
        st.write("Dataset: Berlin EmoDB")
        st.write("Training samples:", meta["train_samples"])
        st.write("Test samples:", meta["test_samples"])
        st.write("Selected algorithm:", meta["selected_model"])
        st.info(
            "This model was trained on acted German speech "
            "and recognizes seven emotion classes."
        )

    else:
        model_path = ENGLISH_MODEL_PATH
        model = load_model(str(model_path))

        st.divider()
        st.subheader("English model information")
        st.write("Dataset: Custom English recordings")
        st.write("Training recordings: 10")
        st.write("Feature dimensions: 893")
        st.write("Algorithm: SVM")
        st.write("Validation: Leave-One-Out")
        st.warning(
            "Experimental model: only 10 recordings from "
            "two emotion classes. Its 90% leave-one-out "
            "accuracy is preliminary and does not establish "
            "performance on unseen speakers."
        )

    st.divider()
    st.caption("Feature extraction: 893-dimensional speech features")


# Main tabs
t1, t2, t3 = st.tabs([
    "🎧 Predict",
    "📊 Evaluation",
    "🌍 Language experiment"
])



# --------------------------------------------------
# TAB 1: AUDIO PREDICTION
# --------------------------------------------------

with t1:
    st.subheader("Speech Emotion Prediction")

    input_method = st.radio(
        "Choose how to provide your voice:",
        ["Microphone recording", "Upload audio file"],
        horizontal=True
    )

    audio = None

    if input_method == "Microphone recording":
        st.write("Click the microphone button and speak.")
        audio = st.audio_input("Record your voice")

    else:
        st.write(
            "Upload a WAV, FLAC, MP3 or OGG recording "
            "as a backup or for testing."
        )

        audio = st.file_uploader(
            "Choose an audio file",
            type=["wav", "flac", "mp3", "ogg"]
        )

    if audio is not None:
        st.audio(audio)

        audio_path = None

        try:
            suffix = Path(
                getattr(audio, "name", "recording.wav")
            ).suffix or ".wav"

            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False
            ) as f:
                f.write(audio.getvalue())
                audio_path = f.name

            # Load and process audio
            y, sr = librosa.load(
                audio_path,
                sr=TARGET_SR,
                mono=True
            )

            if len(y) == 0:
                st.error("The recording is empty. Please record again.")
                st.stop()

            features = extract_features(
                audio_array=y,
                sample_rate=sr
            ).reshape(1, -1)

            # Predict emotion
            prediction = model.predict(features)[0]

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(features)[0]
                classes = model.classes_
            else:
                probabilities = np.array([1.0])
                classes = [prediction]

            ranked = sorted(
                zip(classes, probabilities),
                key=lambda item: item[1],
                reverse=True
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted emotion",
                str(prediction).upper()
            )

            col2.metric(
                "Highest class score",
                f"{max(probabilities) * 100:.1f}%"
            )

            st.caption(
                "The model identifies vocal emotion patterns. "
                "Its score is not proof of a person's actual "
                "emotional state."
            )

            # Emotion scores
            st.subheader("Emotion class scores")

            score_df = pd.DataFrame(
                {"Score": [float(v) for _, v in ranked]},
                index=[str(k) for k, _ in ranked]
            )

            st.bar_chart(score_df)

            # Waveform
            st.subheader("Speech waveform")

            fig, ax = plt.subplots(figsize=(10, 2.5))
            ax.plot(
                np.arange(len(y)) / sr,
                y,
                linewidth=0.5
            )

            ax.set(
                xlabel="Time (seconds)",
                ylabel="Amplitude",
                title="Speech waveform"
            )

            st.pyplot(fig)
            plt.close(fig)

            # Spectrogram
            st.subheader("Speech spectrogram")

            spec = librosa.amplitude_to_db(
                np.abs(librosa.stft(y)),
                ref=np.max
            )

            fig, ax = plt.subplots(figsize=(10, 3))

            image = librosa.display.specshow(
                spec,
                sr=sr,
                x_axis="time",
                y_axis="hz",
                ax=ax
            )

            ax.set_title("Log-amplitude spectrogram")
            fig.colorbar(image, ax=ax)

            st.pyplot(fig)
            plt.close(fig)

            # Voice Analysis Dashboard
            st.divider()
            st.subheader("Voice Analysis Dashboard")

            hop = 256
            frame_length = 1024

            # Fundamental frequency / pitch
            pitch = librosa.yin(
                y,
                fmin=65,
                fmax=400,
                sr=sr,
                frame_length=frame_length,
                hop_length=hop
            )

            # RMS energy
            rms = librosa.feature.rms(
                y=y,
                frame_length=frame_length,
                hop_length=hop
            )[0]

            # Match frame lengths
            frame_count = min(len(pitch), len(rms))
            pitch = pitch[:frame_count]
            rms = rms[:frame_count]

            # Ignore low-energy frames when estimating voiced pitch
            energy_threshold = max(float(np.max(rms)) * 0.10, 1e-5)
            voiced_mask = (
                np.isfinite(pitch) &
                (pitch >= 65) &
                (pitch <= 400) &
                (rms > energy_threshold)
            )

            voiced_pitch = pitch[voiced_mask]

            # Other voice characteristics
            centroid = librosa.feature.spectral_centroid(
                y=y, sr=sr, n_fft=frame_length, hop_length=hop
            )[0]

            zcr = librosa.feature.zero_crossing_rate(
                y, frame_length=frame_length, hop_length=hop
            )[0]

            flatness = librosa.feature.spectral_flatness(y=y)[0]

            mean_rms = float(np.mean(rms))
            loudness_db = 20 * np.log10(mean_rms + 1e-10)

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Average pitch",
                f"{np.mean(voiced_pitch):.1f} Hz"
                if voiced_pitch.size else "Unavailable"
            )

            c2.metric(
                "Minimum pitch",
                f"{np.min(voiced_pitch):.1f} Hz"
                if voiced_pitch.size else "Unavailable"
            )

            c3.metric(
                "Maximum pitch",
                f"{np.max(voiced_pitch):.1f} Hz"
                if voiced_pitch.size else "Unavailable"
            )

            c4.metric(
                "Pitch range",
                f"{np.ptp(voiced_pitch):.1f} Hz"
                if voiced_pitch.size else "Unavailable"
            )

            c5, c6, c7, c8 = st.columns(4)

            c5.metric("Mean RMS energy", f"{mean_rms:.4f}")
            c6.metric("Relative level", f"{loudness_db:.1f} dBFS")
            c7.metric("Spectral centroid", f"{np.mean(centroid):.1f} Hz")
            c8.metric("Zero crossing rate", f"{np.mean(zcr):.4f}")

            st.caption(
                "dBFS is a digital signal level, not calibrated "
                "sound pressure or a direct measure of perceived loudness."
            )

            # Pitch contour
            st.subheader("Pitch variation over time")

            pitch_times = librosa.frames_to_time(
                np.arange(frame_count),
                sr=sr,
                hop_length=hop
            )

            visible_pitch = np.where(
                voiced_mask, pitch, np.nan
            )

            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot(pitch_times, visible_pitch)
            ax.set(
                xlabel="Time (seconds)",
                ylabel="Pitch (Hz)",
                title="Fundamental frequency (F0) contour"
            )
            ax.set_ylim(50, 420)
            ax.grid(True, alpha=0.3)

            st.pyplot(fig)
            plt.close(fig)

            # Additional voice quality indicators
            st.subheader("Voice quality indicators")

            q1, q2 = st.columns(2)

            q1.metric(
                "Spectral flatness",
                f"{np.mean(flatness):.4f}"
            )

            q2.metric(
                "Average spectral centroid",
                f"{np.mean(centroid):.1f} Hz"
            )

            st.caption(
                "Spectral flatness and centroid provide clues about "
                "the sound spectrum. They are not direct measurements "
                "of harshness, smoothness or breathiness."
            )

            with st.expander("How to understand these measurements"):
                st.markdown("""
                - **Pitch:** Fundamental frequency of the voice.
                - **Pitch range:** Difference between maximum and minimum pitch.
                - **RMS energy:** Average signal energy.
                - **Spectral centroid:** Indicates spectral brightness.
                - **Zero crossing rate:** How frequently the waveform crosses zero.
                - **Spectral flatness:** Indicates how noise-like or tone-like
                  the spectrum is.

                These measurements describe vocal acoustics. They do not
                independently determine a person's emotion.
                """)


        except Exception as e:
            st.error(f"Could not analyse audio: {e}")

        finally:
            if audio_path is not None:
                Path(audio_path).unlink(missing_ok=True)

    else:
        st.info(
            "Record your voice using the microphone "
            "or choose the upload option."
        )



# --------------------------------------------------
# TAB 2: GERMAN MODEL EVALUATION
# --------------------------------------------------

with t2:
    st.subheader("Official EmoDB evaluation")

    st.write(
        "These results come from the German EmoDB "
        "speaker-disjoint test set."
    )

    if selected_model != "German EmoDB":
        st.info(
            "The official EmoDB evaluation below belongs "
            "to the German model, not the English model."
        )

    comparison_path = ROOT / "reports" / "model_comparison.csv"

    if comparison_path.exists():
        df = pd.read_csv(comparison_path)

        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )

        metric_columns = [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1"
        ]

        available_columns = [
            c for c in metric_columns if c in df.columns
        ]

        if "model" in df.columns and available_columns:
            st.subheader("Model comparison")

            st.bar_chart(
                df.set_index("model")[available_columns]
            )

        for name in ["svm", "random_forest"]:
            image_path = ROOT / "reports" / f"confusion_{name}.png"

            if image_path.exists():
                st.image(
                    str(image_path),
                    caption=(
                        f"{name.replace('_', ' ').title()} "
                        "confusion matrix"
                    )
                )

    else:
        st.info("Run python train.py to generate evaluation metrics.")

    # English experimental evaluation
    st.divider()
    st.subheader("English experimental model")

    st.write("Custom English recording experiment:")

    english_report = ROOT / "reports" / "english_experiment.txt"

    st.info(
        "The English model was evaluated using leave-one-out "
        "cross-validation on 10 recordings. Its preliminary "
        "accuracy was 90% (9 out of 10). This small experiment "
        "must not be treated as generalization accuracy."
    )


# --------------------------------------------------
# TAB 3: CUSTOM LANGUAGE EVALUATION
# --------------------------------------------------

with t3:
    st.subheader("Cross-language evaluation")

    st.write(
        "This experiment evaluates the German model unchanged "
        "on labelled English or Telugu recordings."
    )

    st.markdown("""
    **Dataset preparation**

    Create `data/custom_audio/labels.csv` with columns:

    `filepath,emotion`

    Place WAV recordings inside `data/custom_audio/wav/`.

    Allowed labels:

    `anger`, `boredom`, `disgust`, `fear`,
    `happiness`, `neutral`, `sadness`

    Then run:

    `python evaluate_custom.py`
    """)

    custom_report = (
        ROOT / "reports" / "custom_language_evaluation.csv"
    )

    if custom_report.exists():
        st.subheader("Custom recording predictions")

        custom_df = pd.read_csv(custom_report)

        st.dataframe(
            custom_df,
            width="stretch",
            hide_index=True
        )

        if {"emotion", "predicted_emotion"}.issubset(custom_df.columns):
            st.caption(
                "The report compares actual and predicted labels "
                "for the custom recordings."
            )
    else:
        st.info(
            "No custom-language evaluation report found yet. "
            "Run python evaluate_custom.py."
        )


st.divider()

st.caption(
    "Speech Emotion Recognition | Minor Project | "
    "Electronics and Communication Engineering"
)
