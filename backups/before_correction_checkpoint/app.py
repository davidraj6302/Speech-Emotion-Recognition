"""Streamlit Speech Recognition and Speech Emotion Classification Application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config.emotion_labels import TARGET_SEVEN_EMOTIONS, describe_class_coverage
from config.settings import (
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    NEW_MODELS_DIR,
    REPORTS_DIR,
    STT_CONFIG,
)
from src.audio.loader import AudioLoadError
from src.audio.preprocessing import AudioValidationError, ProcessedAudio, preprocess_audio
from src.features.mfcc_extractor import (
    extract_mfcc_39,
    extract_mfcc_static_13,
    extract_pooled_mfcc_39,
    get_feature_metadata,
)
from src.inference.predictor import (
    ModelDescriptor,
    PredictionOutput,
    discover_available_models,
    predict_emotion,
)
from src.models.neutral_baseline import NeutralSpeechBaseline
from src.speech_recognition.transcriber import TranscriptionResult, transcribe_audio

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ Speech Recognition & Speech Emotion Classification")
st.caption(
    "Digital Speech Signal Processing | MFCC (13/39-dim & Legacy 893-dim) | "
    "Classical ML, HMM, DNN, HNN, Hybrid & Local Whisper ASR"
)


@st.cache_data(ttl=30)
def load_json_cached(path_str: str) -> Optional[Dict[str, Any]]:
    p = Path(path_str)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_resource
def load_neutral_baseline_cached() -> Optional[NeutralSpeechBaseline]:
    p = NEW_MODELS_DIR / "neutral_baseline" / "neutral_baseline.joblib"
    if not p.is_file():
        return None
    return NeutralSpeechBaseline.load(p)


def _render_waveform_and_spectrogram(proc: ProcessedAudio) -> None:
    y = proc.signal
    sr = proc.sample_rate

    c_wave, c_spec = st.columns(2)
    with c_wave:
        st.subheader("Speech Waveform (16 kHz Normalized)")
        fig, ax = plt.subplots(figsize=(8, 2.8))
        ax.plot(np.arange(len(y)) / sr, y, linewidth=0.6, color="#1f77b4")
        ax.set(xlabel="Time (s)", ylabel="Amplitude", title="Preprocessed Speech Waveform")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c_spec:
        st.subheader("Speech Spectrogram")
        spec = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        fig, ax = plt.subplots(figsize=(8, 2.8))
        img = librosa.display.specshow(spec, sr=sr, x_axis="time", y_axis="hz", ax=ax)
        ax.set_title("Log-Amplitude STFT Spectrogram")
        fig.colorbar(img, ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def _render_voice_dashboard(proc: ProcessedAudio) -> None:
    st.divider()
    st.subheader("Voice Analysis Dashboard")

    y = proc.signal
    sr = proc.sample_rate
    hop = 256
    frame_length = 1024

    pitch = librosa.yin(y, fmin=65, fmax=400, sr=sr, frame_length=frame_length, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop)[0]
    frame_count = min(len(pitch), len(rms))
    pitch = pitch[:frame_count]
    rms = rms[:frame_count]

    energy_threshold = max(float(np.max(rms)) * 0.10, 1e-5)
    voiced_mask = (
        np.isfinite(pitch)
        & (pitch >= 65)
        & (pitch <= 400)
        & (rms > energy_threshold)
    )
    voiced_pitch = pitch[voiced_mask]

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=frame_length, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    mean_rms = float(np.mean(rms))
    loudness_db = 20.0 * np.log10(mean_rms + 1e-10)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average pitch", f"{np.mean(voiced_pitch):.1f} Hz" if voiced_pitch.size else "Unavailable")
    c2.metric("Minimum pitch", f"{np.min(voiced_pitch):.1f} Hz" if voiced_pitch.size else "Unavailable")
    c3.metric("Maximum pitch", f"{np.max(voiced_pitch):.1f} Hz" if voiced_pitch.size else "Unavailable")
    c4.metric("Pitch range", f"{np.ptp(voiced_pitch):.1f} Hz" if voiced_pitch.size else "Unavailable")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Mean RMS energy", f"{mean_rms:.4f}")
    c6.metric("Relative level", f"{loudness_db:.1f} dBFS")
    c7.metric("Spectral centroid", f"{np.mean(centroid):.1f} Hz")
    c8.metric("Zero crossing rate", f"{np.mean(zcr):.4f}")

    st.caption(
        "dBFS is a digital signal level, not calibrated sound pressure or a direct measure of perceived loudness."
    )

    pitch_times = librosa.frames_to_time(np.arange(frame_count), sr=sr, hop_length=hop)
    visible_pitch = np.where(voiced_mask, pitch, np.nan)
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(pitch_times, visible_pitch, color="#2b8cbe")
    ax.set(xlabel="Time (s)", ylabel="Pitch (Hz)", title="Fundamental Frequency (F0) Contour")
    ax.set_ylim(50, 420)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    q1, q2 = st.columns(2)
    q1.metric("Spectral flatness", f"{np.mean(flatness):.4f}")
    q2.metric("Average spectral centroid", f"{np.mean(centroid):.1f} Hz")

    with st.expander("How to understand these acoustic measurements"):
        st.markdown(
            """
            - **Pitch (F0):** Fundamental frequency of voiced speech.
            - **Pitch range:** Difference between maximum and minimum voiced pitch.
            - **RMS energy:** Short-time signal amplitude energy.
            - **Spectral centroid:** Center of mass of the magnitude spectrum (brightness indicator).
            - **Zero crossing rate:** Rate of waveform sign changes.
            - **Spectral flatness:** Tone-like vs noise-like spectral distribution.

            These measurements describe vocal acoustics. They do not independently determine a speaker's internal emotion.
            """
        )


def _render_emotion_results(pred: PredictionOutput) -> None:
    if pred.coverage_warning:
        st.warning(pred.coverage_warning)

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Emotion Pattern", pred.predicted_emotion.upper())
    col2.metric("Top Class Score", f"{pred.top_score * 100:.1f}%")
    col3.metric("Feature Config", pred.feature_config)

    st.caption(
        f"**Score type (`{pred.score_type}`):** {pred.score_explanation} "
        "Emotion classification reflects acoustic vocal patterns, not proof of internal emotional state."
    )

    score_df = pd.DataFrame(
        {"Score": list(pred.class_scores.values())},
        index=list(pred.class_scores.keys()),
    )
    st.bar_chart(score_df)


def _render_asr_results(asr_res: Optional[TranscriptionResult]) -> None:
    if asr_res is None:
        st.info("Enable Speech-to-Text in the sidebar or click Transcribe to generate spoken text.")
        return
    if asr_res.success:
        lang_str = f"{asr_res.language} ({asr_res.language_probability * 100:.1f}%)" if asr_res.language else "unknown"
        st.success(f"**Recognized Text:** {asr_res.text if asr_res.text else '(no speech words detected)'}")
        st.caption(f"Engine: `{asr_res.backend}` (`{asr_res.model_size}`) | Detected language: `{lang_str}` | Independent of emotion classifier.")
        if asr_res.segments:
            with st.expander("Timestamped transcript segments"):
                st.dataframe(pd.DataFrame(asr_res.segments), width="stretch", hide_index=True)
    else:
        st.warning(f"Speech-to-Text unavailable: {asr_res.error}")
        if asr_res.setup_hint:
            st.info(asr_res.setup_hint)


# ------------------------------------------------------------------
# Discover validated models & populate sidebar
# ------------------------------------------------------------------
available_models = discover_available_models()
if not available_models:
    st.error("No trained emotion models found. Run `python train.py` or `python -m src.training.run_all`.")
    st.stop()

with st.sidebar:
    st.header("Model Selection")
    model_keys = list(available_models.keys())
    selected_key = st.selectbox(
        "Choose a trained emotion model:",
        options=model_keys,
        format_func=lambda k: available_models[k].display_name,
    )
    selected_desc: ModelDescriptor = available_models[selected_key]

    st.divider()
    st.subheader("Selected Model Summary")
    st.write("**Dataset:**", selected_desc.dataset)
    st.write("**Language:**", selected_desc.language)
    st.write("**Features:**", selected_desc.feature_config)
    st.write("**Classes:**", f"{len(selected_desc.classes)} ({', '.join(selected_desc.classes)})")

    cov = describe_class_coverage(selected_desc.classes)
    if not cov["is_full_seven_target"]:
        st.warning(
            f"Supports {len(selected_desc.classes)} classes; missing from 7-emotion target: "
            f"{', '.join(cov['missing_from_target_seven'])}."
        )

    st.divider()
    st.header("Speech-to-Text (Independent)")
    enable_asr = st.checkbox("Enable Speech-to-Text transcription", value=True)
    asr_lang = st.selectbox(
        "Spoken language",
        options=["auto", "en", "de", "te", "hi", "fr", "es"],
        index=0,
    )
    asr_model_size = st.selectbox(
        "Whisper model size (local offline)",
        options=["tiny", "base"],
        index=0,
    )

# ------------------------------------------------------------------
# Shared Audio Acquisition Bar (Preserves Microphone + Upload)
# ------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Audio Input (Microphone Recording or File Upload)")
    input_method = st.radio(
        "Choose how to provide your voice:",
        ["Microphone recording", "Upload audio file"],
        horizontal=True,
    )

    audio_widget = None
    if input_method == "Microphone recording":
        audio_widget = st.audio_input("Record your voice")
    else:
        audio_widget = st.file_uploader(
            "Choose an audio file (WAV, FLAC, MP3, OGG)",
            type=["wav", "flac", "mp3", "ogg"],
        )

proc_audio: Optional[ProcessedAudio] = None
emotion_pred: Optional[PredictionOutput] = None
asr_result: Optional[TranscriptionResult] = None
audio_error: Optional[str] = None

if audio_widget is not None:
    st.audio(audio_widget)
    raw_bytes = audio_widget.getvalue()
    fname = getattr(audio_widget, "name", "recording.wav") or "recording.wav"
    try:
        with st.spinner("Preprocessing audio and running selected model..."):
            proc_audio = preprocess_audio(audio_bytes=raw_bytes, filename=fname)
            for w in proc_audio.warnings:
                st.warning(w)
            emotion_pred = predict_emotion(proc_audio, model_key=selected_key)
        if enable_asr:
            with st.spinner(f"Transcribing speech locally ({asr_model_size})..."):
                asr_result = transcribe_audio(
                    audio=proc_audio,
                    language=asr_lang,
                    model_size=asr_model_size,
                    local_files_only=False,
                )
    except (AudioLoadError, AudioValidationError) as exc:
        audio_error = str(exc)
        st.error(f"Audio validation error: {audio_error}")
    except Exception as exc:
        audio_error = str(exc)
        st.error(f"Could not analyse audio: {audio_error}")

# ------------------------------------------------------------------
# 11 Organized Tabs
# ------------------------------------------------------------------
tabs = st.tabs([
    "1. Home / Overview",
    "2. Speech-to-Text",
    "3. Emotion Recognition",
    "4. Combined Prediction",
    "5. MFCC Analysis",
    "6. Model Comparison",
    "7. Training History",
    "8. Confusion Matrices",
    "9. Neutral Baseline",
    "10. Dataset Info",
    "11. Model Info",
])

# 1. HOME / PROJECT OVERVIEW
with tabs[0]:
    st.subheader("System Architecture & Project Overview")
    st.markdown(
        """
        This application implements a research-oriented **Speech Recognition** and **Speech Emotion Classification**
        system built on the existing Berlin EmoDB and Custom English baselines.

        **Core Capabilities:**
        1. **Unified Audio Preprocessing:** Mono conversion, 16 kHz resampling, silence trimming (`top_db=30`), peak normalization, and corrupt/silent/short audio validation.
        2. **Multi-Configuration MFCC Features:** 13-dimensional Static MFCC, 39-dimensional MFCC (13 static + 13 Δ + 13 ΔΔ), and preserved Legacy 893-dimensional DSP vectors.
        3. **Diverse Model Families:** Classical ML (SVM, Random Forest), Sequential Gaussian HMM, PyTorch DNN, PyTorch Hierarchical Neural Network (HNN), and DNN-HNN (+HMM) Hybrid models.
        4. **Neutral Speech Baseline:** Separate one-class / Mahalanobis acoustic deviation model trained strictly on neutral recordings.
        5. **Independent Local Speech-to-Text:** Offline `faster-whisper` transcription kept strictly decoupled from emotion classification.
        """
    )
    st.info(
        "Scientific Note: Emotion predictions reflect acoustic vocal expression patterns learned from acted speech datasets, "
        "not a diagnostic measurement of a speaker's internal emotional state."
    )

# 2. SPEECH-TO-TEXT
with tabs[1]:
    st.subheader("Speech-to-Text Transcription (Local Offline ASR)")
    if proc_audio is None:
        st.info("Record or upload an audio clip above to transcribe spoken words.")
    else:
        if not enable_asr:
            st.info("Speech-to-Text is currently unchecked in the sidebar. Enable it to transcribe.")
        _render_asr_results(asr_result)

# 3. EMOTION RECOGNITION
with tabs[2]:
    st.subheader("Emotion Recognition & Voice Analysis Dashboard")
    if proc_audio is None or emotion_pred is None:
        st.info("Record or upload an audio clip above to run emotion classification.")
    else:
        _render_emotion_results(emotion_pred)
        _render_waveform_and_spectrogram(proc_audio)
        _render_voice_dashboard(proc_audio)

# 4. COMBINED PREDICTION
with tabs[3]:
    st.subheader("Combined Speech Recognition & Emotion Prediction")
    if proc_audio is None or emotion_pred is None:
        st.info("Record or upload an audio clip above to view combined ASR + SER + MFCC results.")
    else:
        c_left, c_right = st.columns([1.2, 1.0])
        with c_left:
            st.markdown("#### Predicted Emotion & Scores")
            _render_emotion_results(emotion_pred)
        with c_right:
            st.markdown("#### Recognized Speech Text")
            _render_asr_results(asr_result)
            st.markdown("#### Signal & Feature Summary")
            m39 = extract_mfcc_39(audio=proc_audio)
            m13 = extract_mfcc_static_13(audio=proc_audio)
            st.write(f"- **Active duration (trimmed):** {proc_audio.duration_sec:.2f} s (raw: {proc_audio.raw_duration_sec:.2f} s)")
            st.write(f"- **Selected model:** `{emotion_pred.model_name}`")
            st.write(f"- **Static MFCC shape:** `{m13.shape}` (frames × 13)")
            st.write(f"- **39-dim MFCC shape:** `{m39.shape}` (frames × 39)")
        _render_waveform_and_spectrogram(proc_audio)

# 5. MFCC ANALYSIS
with tabs[4]:
    st.subheader("MFCC Feature Analysis (13-Dim Static & 39-Dim MFCC + Δ + ΔΔ)")
    if proc_audio is not None:
        m13 = extract_mfcc_static_13(audio=proc_audio)
        m39 = extract_mfcc_39(audio=proc_audio)
        p39 = extract_pooled_mfcc_39(audio=proc_audio)

        k1, k2, k3 = st.columns(3)
        k1.metric("Frames extracted", str(m39.shape[0]))
        k2.metric("Static MFCC dim", str(m13.shape[1]))
        k3.metric("39-dim MFCC+Δ+ΔΔ pooled", str(p39.shape[0]))

        fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True)
        times = np.arange(m39.shape[0]) * (160 / 16000.0)
        for ax, sub, title in [
            (axes[0], m39[:, :13].T, "Static MFCC (0..12)"),
            (axes[1], m39[:, 13:26].T, "First-Order Delta MFCC (0..12)"),
            (axes[2], m39[:, 26:39].T, "Second-Order Delta-Delta MFCC (0..12)"),
        ]:
            im = ax.imshow(sub, aspect="auto", origin="lower", extent=[0, max(times[-1], 0.1), 0, 13], cmap="coolwarm")
            ax.set_ylabel("Coeff")
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
        axes[-1].set_xlabel("Time (s)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        stat_df = pd.DataFrame({
            "MFCC Index": [f"MFCC_{i}" for i in range(13)],
            "Static Mean": np.mean(m39[:, :13], axis=0).round(3),
            "Static Std": np.std(m39[:, :13], axis=0).round(3),
            "Delta Mean Abs": np.mean(np.abs(m39[:, 13:26]), axis=0).round(3),
            "Delta2 Mean Abs": np.mean(np.abs(m39[:, 26:39]), axis=0).round(3),
        })
        st.dataframe(stat_df, width="stretch", hide_index=True)
    else:
        st.info("Upload or record audio above to inspect live 13-dim and 39-dim MFCC matrices.")
        ex_fig = FIGURES_DIR / "mfcc_39_example.png"
        if ex_fig.is_file():
            st.image(str(ex_fig), caption="Reference 39-dim MFCC Visualization (EmoDB Test Sample)")

# 6. MODEL COMPARISON
with tabs[5]:
    st.subheader("Berlin EmoDB Speaker-Disjoint Test Model Comparison")
    comp_csv = METRICS_DIR / "model_comparison.csv"
    if comp_csv.is_file():
        df_comp = pd.read_csv(comp_csv)
        st.dataframe(df_comp, width="stretch", hide_index=True)
        comp_png = FIGURES_DIR / "model_comparison.png"
        if comp_png.is_file():
            st.image(str(comp_png), caption="Held-Out EmoDB Test Accuracy & Macro F1 Comparison")

        roc_files = sorted(FIGURES_DIR.glob("*_roc_curves.png"))
        if roc_files:
            chosen_roc = st.selectbox("Inspect ROC / PR curves for model:", options=[f.stem.replace("_roc_curves", "") for f in roc_files])
            c_r, c_p = st.columns(2)
            rp = FIGURES_DIR / f"{chosen_roc}_roc_curves.png"
            pp = FIGURES_DIR / f"{chosen_roc}_pr_curves.png"
            if rp.is_file():
                c_r.image(str(rp), caption=f"{chosen_roc} ROC Curves")
            if pp.is_file():
                c_p.image(str(pp), caption=f"{chosen_roc} Precision-Recall Curves")
    else:
        st.info("Run `python -m src.evaluation.run_evaluation` to generate model comparison metrics.")

    st.divider()
    st.subheader("Cross-Language Experiment (Custom English Dataset — Separate Protocol)")
    custom_csv = REPORTS_DIR / "custom_language_evaluation.csv"
    if custom_csv.is_file():
        st.dataframe(pd.read_csv(custom_csv), width="stretch", hide_index=True)
    else:
        st.info("Run `python evaluate_custom.py` or `python -m src.evaluation.run_evaluation` to populate.")

# 7. TRAINING HISTORY
with tabs[6]:
    st.subheader("Training & Validation Curves (Real Experiment Logs)")
    st.caption(
        "Neural models (DNN, HNN, DNN-HNN Hybrid) plot actual epoch-wise training vs validation loss and accuracy. "
        "Classical ML and HMM display speaker-disjoint cross-validation / state-tuning curves."
    )
    neural_opts = [
        ("DNN (39-dim MFCC)", "dnn"),
        ("HNN (39-dim MFCC Hierarchical)", "hnn"),
        ("DNN-HNN Hybrid (Feature Fusion)", "hybrid"),
    ]
    sel_hist_label, sel_hist_slug = st.selectbox(
        "Select neural model training history:",
        options=neural_opts,
        format_func=lambda x: x[0],
    )
    combo_png = FIGURES_DIR / f"{sel_hist_slug}_training_history.png"
    hist_csv = FIGURES_DIR / f"{sel_hist_slug}_history.csv"
    if combo_png.is_file():
        st.image(str(combo_png), caption=f"{sel_hist_label} — Actual Loss & Accuracy History")
    if hist_csv.is_file():
        with st.expander("View epoch-by-epoch CSV log"):
            st.dataframe(pd.read_csv(hist_csv), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Classical Cross-Validation & HMM State Selection")
    cv_imgs = sorted(FIGURES_DIR.glob("classical_cv_*.png"))
    if cv_imgs:
        cols = st.columns(2)
        for idx, p in enumerate(cv_imgs):
            cols[idx % 2].image(str(p), caption=p.stem)
    hmm_val_png = FIGURES_DIR / "hmm_state_validation.png"
    hmm_tr_png = FIGURES_DIR / "hmm_transition_matrices.png"
    if hmm_val_png.is_file():
        c1, c2 = st.columns(2)
        c1.image(str(hmm_val_png), caption="HMM State Validation Curve")
        if hmm_tr_png.is_file():
            c2.image(str(hmm_tr_png), caption="Learned HMM Transition Matrices")

# 8. CONFUSION MATRICES
with tabs[7]:
    st.subheader("Held-Out Test Confusion Matrices & Per-Class Metrics")
    cm_files = sorted(FIGURES_DIR.glob("confusion_*.png"))
    if cm_files:
        cm_choice = st.selectbox(
            "Select evaluated model:",
            options=[p.stem.replace("confusion_", "") for p in cm_files],
        )
        c1, c2 = st.columns(2)
        c1.image(str(FIGURES_DIR / f"confusion_{cm_choice}.png"), caption=f"Confusion Matrix ({cm_choice})")
        pc_path = FIGURES_DIR / f"per_class_{cm_choice}.png"
        if pc_path.is_file():
            c2.image(str(pc_path), caption=f"Per-Class Precision / Recall / F1 ({cm_choice})")
    else:
        st.info("No confusion matrices found yet. Run `python -m src.evaluation.run_evaluation`.")

# 9. NEUTRAL BASELINE ANALYSIS
with tabs[8]:
    st.subheader("Neutral-Only Speech Baseline & Emotional Deviation Analysis")
    st.info(
        "Scientific Distinction: A neutral-only model cannot perform 7-class supervised emotion classification. "
        "It learns the acoustic distribution of neutral speech (PCA + Ledoit-Wolf Mahalanobis + One-Class SVM) "
        "and flags emotional speech as out-of-distribution deviation."
    )
    nb_metrics = load_json_cached(str(METRICS_DIR / "neutral_baseline_metrics.json"))
    if nb_metrics:
        ood = nb_metrics["emotional_ood_detection"]
        ind = nb_metrics["neutral_in_distribution"]
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Test ROC-AUC", f"{ood['roc_auc']:.4f}")
        n2.metric("Test PR-AUC", f"{ood['pr_auc']:.4f}")
        n3.metric("Emotional Detection (TPR)", f"{ood['true_positive_rate']*100:.1f}%")
        n4.metric("Neutral Acceptance (TNR)", f"{ind['acceptance_rate_tnr']*100:.1f}%")

        nb_fig = FIGURES_DIR / "neutral_baseline_analysis.png"
        if nb_fig.is_file():
            st.image(str(nb_fig), caption="Neutral vs Emotional Deviation Analysis")

        if "per_emotion_deviation" in nb_metrics:
            st.markdown("#### Per-Emotion Mean Deviation from Neutral Reference")
            st.dataframe(pd.DataFrame.from_dict(nb_metrics["per_emotion_deviation"], orient="index"), width="stretch")

        if proc_audio is not None:
            nb_model = load_neutral_baseline_cached()
            if nb_model is not None:
                is_dev, dist = nb_model.predict_deviation(extract_pooled_mfcc_39(audio=proc_audio).reshape(1, -1))
                st.markdown("#### Live Neutral-Baseline Check on Current Audio")
                st.write(
                    f"**Mahalanobis Distance:** `{dist[0]:.2f}` (calibrated threshold: `{nb_model.threshold:.2f}`) -> "
                    f"**{'Emotional / OOD Deviation' if is_dev[0] else 'Consistent with Neutral Speech'}**"
                )
    else:
        st.info("Run `python -m src.training.train_neutral` to generate Neutral Baseline results.")

# 10. DATASET INFORMATION
with tabs[9]:
    st.subheader("Dataset Validation & Speaker-Disjoint Split Summary")
    val_json = load_json_cached(str(METRICS_DIR / "dataset_validation.json"))
    split_json = load_json_cached(str(EXPERIMENTS_DIR / "emodb_split_manifest_summary.json"))

    if val_json and split_json:
        emo = val_json["emodb"]
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("EmoDB Total", emo["total_records"])
        d2.metric("Validation Status", "PASSED" if emo["is_valid"] else "CHECK")
        d3.metric("Speaker Overlaps", str(len(emo["speaker_overlaps"])))
        d4.metric("Imbalance Ratio", str(emo["imbalance_ratio_max_min"]))

        st.write("**Missing from 7-target emotions in EmoDB:**", emo["class_coverage"].get("missing_from_target_seven", []))
        dist_fig = FIGURES_DIR / "dataset_distribution.png"
        if dist_fig.is_file():
            st.image(str(dist_fig), caption="Berlin EmoDB Speaker-Disjoint Split Class Counts")

        st.markdown("#### EmoDB Split Manifest Details")
        st.json(split_json["splits"])

        st.markdown("#### Custom English Experimental Dataset (`data/custom_audio/`)")
        st.json(val_json["custom_english"])
    else:
        st.info("Run `python -m src.training.validate_dataset` to generate dataset reports.")

# 11. MODEL INFORMATION
with tabs[10]:
    st.subheader(f"Detailed Model Information: {selected_desc.display_name}")
    st.write("**Model Key:**", f"`{selected_desc.key}`")
    st.write("**Model Family:**", f"`{selected_desc.model_family}`")
    st.write("**Dataset & Language:**", f"{selected_desc.dataset} (`{selected_desc.language}`)")
    st.write("**Supported Classes:**", ", ".join(selected_desc.classes))
    st.write("**Target Emotions Not Trained:**", ", ".join(describe_class_coverage(selected_desc.classes)["missing_from_target_seven"]) or "None")
    st.write("**Score Interpretation:**", selected_desc.score_type)

    if selected_desc.metadata_path and Path(selected_desc.metadata_path).is_file():
        raw_meta = json.loads(Path(selected_desc.metadata_path).read_text(encoding="utf-8"))
        # Omit large history arrays in summary view
        display_meta = {k: v for k, v in raw_meta.items() if k not in ("history", "cv_results", "transition_matrices")}
        st.markdown("#### Model Metadata")
        st.json(display_meta)

    st.markdown("#### Feature Extraction Metadata")
    st.json(get_feature_metadata(selected_desc.feature_config))

st.divider()
st.caption(
    "Speech Emotion Recognition & Speech-to-Text | Minor Project | "
    "Electronics and Communication Engineering"
)
