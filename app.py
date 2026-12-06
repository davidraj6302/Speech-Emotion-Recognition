"""Streamlit Speech Recognition, Neutral-Only Baseline, and Speech Emotion Classification Application."""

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

from config.emotion_labels import describe_class_coverage
from config.settings import (
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    NEW_MODELS_DIR,
    REPORTS_DIR,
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
from src.models.neutral_baseline import NeutralPrediction, NeutralSpeechBaseline
from src.speech_recognition.transcriber import (
    SUPPORTED_WHISPER_LANGUAGES,
    TranscriptionResult,
    transcribe_audio,
)

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ Speech Recognition & Neutral-Baseline Emotion Analysis")
st.caption(
    "Strict Neutral-Only Anomaly Detection (Primary) | Decoupled Local Whisper ASR | "
    "Experimental Supervised Multiclass SER Models"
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


def _render_original_vs_processed_waveforms(proc: ProcessedAudio) -> None:
    raw_mono = proc.raw_signal if proc.raw_signal.ndim == 1 else np.mean(proc.raw_signal, axis=-1 if proc.raw_signal.shape[-1] <= 8 else 0)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Original Waveform ({proc.raw_sample_rate} Hz, {proc.raw_duration_sec:.2f} s)")
        fig, ax = plt.subplots(figsize=(8, 2.6))
        t_raw = np.arange(len(raw_mono)) / float(proc.raw_sample_rate)
        ax.plot(t_raw, raw_mono, linewidth=0.6, color="#7f7f7f")
        ax.set(xlabel="Time (s)", ylabel="Amplitude", title="Original Audio (Preserved for Playback)")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.subheader(f"Processed Waveform ({proc.sample_rate} Hz, {proc.duration_sec:.2f} s)")
        fig, ax = plt.subplots(figsize=(8, 2.6))
        t_proc = np.arange(len(proc.signal)) / float(proc.sample_rate)
        ax.plot(t_proc, proc.signal, linewidth=0.6, color="#1f77b4")
        ax.set(xlabel="Time (s)", ylabel="Amplitude", title="Mono 16 kHz, Silence-Trimmed & Peak-Normalized")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def _render_spectrogram(proc: ProcessedAudio) -> None:
    st.subheader("Log-Amplitude STFT Spectrogram")
    spec = librosa.amplitude_to_db(np.abs(librosa.stft(proc.signal)), ref=np.max)
    fig, ax = plt.subplots(figsize=(10, 3.0))
    img = librosa.display.specshow(spec, sr=proc.sample_rate, x_axis="time", y_axis="hz", ax=ax)
    ax.set_title("Log-Amplitude Spectrogram (Processed 16 kHz Audio)")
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

    pitch_times = librosa.frames_to_time(np.arange(frame_count), sr=sr, hop_length=hop)
    visible_pitch = np.where(voiced_mask, pitch, np.nan)
    fig, ax = plt.subplots(figsize=(10, 2.6))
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


def _render_neutral_prediction(neu_pred: Optional[NeutralPrediction]) -> None:
    if neu_pred is None:
        st.warning("Neutral-only baseline model not found. Run `python -m src.training.train_neutral`.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Neutral Baseline Decision", neu_pred.status)
    c2.metric("Neutral Anomaly Score", f"{neu_pred.anomaly_score:.3f}")
    c3.metric("Neutral-Only Threshold", f"{neu_pred.threshold:.3f}")

    if neu_pred.is_deviation:
        st.warning(neu_pred.explanation)
    else:
        st.success(neu_pred.explanation)

    st.caption(
        f"Detector method: `{neu_pred.method}` (trained strictly on neutral recordings; "
        "anomaly score is NOT an emotion probability)."
    )


def _render_emotion_results(pred: Optional[PredictionOutput]) -> None:
    if pred is None:
        st.info("Supervised multiclass emotion prediction is disabled or no supervised model is selected.")
        return
    if pred.coverage_warning:
        st.warning(pred.coverage_warning)

    col1, col2, col3 = st.columns(3)
    col1.metric("Supervised Classifier Estimate", pred.predicted_emotion.upper())
    col2.metric("Top Class Score", f"{pred.top_score * 100:.1f}%")
    col3.metric("Feature Config", pred.feature_config)

    st.caption(
        f"**Score type (`{pred.score_type}`):** {pred.score_explanation} "
        "This comes from a separately trained supervised model, not the neutral-only baseline."
    )

    score_df = pd.DataFrame(
        {"Score": list(pred.class_scores.values())},
        index=list(pred.class_scores.keys()),
    )
    st.bar_chart(score_df)


def _render_asr_results(asr_res: Optional[TranscriptionResult]) -> None:
    if asr_res is None:
        st.info("Enable Speech-to-Text in the sidebar to transcribe spoken words.")
        return
    if asr_res.success:
        lang_str = (
            f"{asr_res.language} ({asr_res.language_probability * 100:.1f}%)"
            if asr_res.language
            else "unknown"
        )
        st.success(f"**Recognized Text:** {asr_res.text if asr_res.text else '(no speech words detected)'}")
        if asr_res.language_uncertain and asr_res.language_note:
            st.warning(asr_res.language_note)
        st.caption(
            f"Engine: `{asr_res.backend}` (`{asr_res.model_size}`) | Detected language: `{lang_str}` | "
            "Independent of emotion and neutral baseline models."
        )
        if asr_res.segments:
            with st.expander("Timestamped transcript segments"):
                st.dataframe(pd.DataFrame(asr_res.segments), width="stretch", hide_index=True)
    else:
        st.warning(f"Speech-to-Text unavailable: {asr_res.error}")
        if asr_res.setup_hint:
            st.info(asr_res.setup_hint)


# ------------------------------------------------------------------
# Session State & Sidebar Configuration
# ------------------------------------------------------------------
if "mic_reset_counter" not in st.session_state:
    st.session_state["mic_reset_counter"] = 0
if "captured_audio_bytes" not in st.session_state:
    st.session_state["captured_audio_bytes"] = None
if "captured_audio_name" not in st.session_state:
    st.session_state["captured_audio_name"] = "recording.wav"

available_models = discover_available_models()
neutral_model = load_neutral_baseline_cached()

with st.sidebar:
    st.header("1. Primary Prediction System")
    if neutral_model is not None:
        st.success(f"Neutral-Only Anomaly Detector (`{neutral_model.method}`)")
        st.caption(
            f"Trained on {neutral_model.neutral_train_stats.get('n_neutral_train_samples', 43)} neutral-only clips. "
            f"Threshold: {neutral_model.threshold:.3f}"
        )
    else:
        st.error("Neutral baseline missing. Run `python -m src.training.train_neutral`.")

    st.divider()
    st.header("2. Experimental Supervised SER")
    supervised_options = ["__none__"] + list(available_models.keys())
    selected_key = st.selectbox(
        "Optional multiclass emotion model:",
        options=supervised_options,
        index=1 if len(supervised_options) > 1 else 0,
        format_func=lambda k: "None (Neutral-Only Mode)" if k == "__none__" else available_models[k].display_name,
    )
    selected_desc: Optional[ModelDescriptor] = available_models.get(selected_key)

    if selected_desc is not None:
        st.caption(
            f"Dataset: {selected_desc.dataset} ({selected_desc.language}) | "
            f"Features: `{selected_desc.feature_config}` | Classes: {len(selected_desc.classes)}"
        )
        cov = describe_class_coverage(selected_desc.classes)
        if not cov["is_full_seven_target"]:
            st.warning(
                f"Predicts {len(selected_desc.classes)} classes; absent from 7-emotion target: "
                f"{', '.join(cov['missing_from_target_seven'])}."
            )

    st.divider()
    st.header("3. Speech-to-Text (Independent)")
    enable_asr = st.checkbox("Enable Speech-to-Text transcription", value=True)
    asr_lang = st.selectbox(
        "Spoken language",
        options=list(SUPPORTED_WHISPER_LANGUAGES.keys()),
        index=0,
        format_func=lambda c: SUPPORTED_WHISPER_LANGUAGES[c],
    )
    asr_model_size = st.selectbox(
        "Whisper model size (local offline)",
        options=["small", "base", "tiny"],
        index=0,
    )

# ------------------------------------------------------------------
# Shared Audio Acquisition Bar (Microphone + Upload)
# ------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Audio Input (Microphone Recording or File Upload)")
    input_method = st.radio(
        "Choose how to provide your voice:",
        ["Microphone recording", "Upload audio file"],
        horizontal=True,
        key="audio_input_mode",
    )

    if input_method == "Microphone recording":
        col_rec, col_ctrl = st.columns([4, 1])
        with col_rec:
            st.markdown("**Record your voice** (click microphone to start/stop; browser native sample rate is resampled to 16 kHz):")
            mic_file = st.audio_input(
                "Record your voice",
                sample_rate=None,  # Browser native rate avoids Windows AudioContext sampleRate errors
                key=f"mic_recorder_{st.session_state['mic_reset_counter']}",
                label_visibility="collapsed",
            )
            if mic_file is not None:
                st.session_state["captured_audio_bytes"] = mic_file.getvalue()
                st.session_state["captured_audio_name"] = getattr(mic_file, "name", "mic_recording.wav") or "mic_recording.wav"
        with col_ctrl:
            st.write("")
            st.write("")
            if st.button("Clear / Record Again", use_container_width=True):
                st.session_state["mic_reset_counter"] += 1
                st.session_state["captured_audio_bytes"] = None
                st.rerun()

        with st.expander("Microphone permissions & troubleshooting"):
            st.markdown(
                """
                - **Localhost / HTTPS required:** Browsers only expose microphone capture on `http://localhost` or `https://` URLs (not plain `http://<LAN-IP>`).
                - **Permission denied:** Click the lock/camera/mic icon in the browser address bar and allow Microphone access, then reload.
                - **Minimum speech length:** Speak clearly for at least **0.5 seconds** (active non-silent duration must exceed `0.25 s`).
                """
            )
    else:
        uploaded = st.file_uploader(
            "Choose an audio file (WAV, FLAC, MP3, OGG)",
            type=["wav", "flac", "mp3", "ogg"],
            key="audio_file_uploader",
        )
        if uploaded is not None:
            st.session_state["captured_audio_bytes"] = uploaded.getvalue()
            st.session_state["captured_audio_name"] = uploaded.name

proc_audio: Optional[ProcessedAudio] = None
neutral_pred: Optional[NeutralPrediction] = None
emotion_pred: Optional[PredictionOutput] = None
asr_result: Optional[TranscriptionResult] = None

active_bytes = st.session_state.get("captured_audio_bytes")
active_name = st.session_state.get("captured_audio_name", "recording.wav")

if active_bytes:
    st.audio(active_bytes)
    try:
        with st.spinner("Preprocessing audio and evaluating models..."):
            proc_audio = preprocess_audio(audio_bytes=active_bytes, filename=active_name)
            for w in proc_audio.warnings:
                st.warning(w)

            if neutral_model is not None:
                pooled39 = extract_pooled_mfcc_39(audio=proc_audio)
                neutral_pred = neutral_model.predict_single(pooled39)

            if selected_desc is not None:
                emotion_pred = predict_emotion(proc_audio, model_key=selected_desc.key)

        if enable_asr:
            with st.spinner(f"Loading Whisper '{asr_model_size}' and transcribing speech..."):
                asr_result = transcribe_audio(
                    audio=proc_audio,
                    language=asr_lang,
                    model_size=asr_model_size,
                    local_files_only=False,
                )
    except (AudioLoadError, AudioValidationError) as exc:
        st.error(f"Audio validation error: {exc}")
    except Exception as exc:
        st.error(f"Could not analyse audio: {exc}")

# ------------------------------------------------------------------
# 11 Organized Tabs
# ------------------------------------------------------------------
tabs = st.tabs([
    "1. Home / Overview",
    "2. Speech-to-Text",
    "3. Neutral Baseline Analysis",
    "4. Emotion Recognition",
    "5. Combined Prediction",
    "6. MFCC Analysis",
    "7. Model Comparison",
    "8. Training History",
    "9. Confusion Matrices",
    "10. Evaluation Metrics",
    "11. Audio Visualization",
])

# 1. HOME / OVERVIEW
with tabs[0]:
    st.subheader("System Architecture & Methodology")
    st.markdown(
        """
        This application integrates **strict neutral-only anomaly detection**, **independent local speech recognition**,
        and **separately evaluated supervised multiclass SER benchmarks**:

        1. **Primary System — Neutral-Only Baseline:** Trained exclusively on **43 neutral EmoDB recordings**
           and calibrated strictly on **9 held-out neutral validation recordings** (zero emotional recordings used in training,
           scaling, or threshold calibration). Detects whether input speech is *Neutral-like* or *Deviates from neutral baseline*.
        2. **Independent Speech-to-Text:** Offline `faster-whisper` (`small` default, with `base` and `tiny` options)
           operating on untrimmed 16 kHz audio to preserve sentence endings.
        3. **Experimental Supervised SER (Separate Comparison):** Classical SVM/RF (13-dim, 39-dim, legacy 893-dim),
           Gaussian HMM, PyTorch DNN, HNN, and DNN-HNN-HMM Hybrid trained on labelled emotion classes.
        """
    )

# 2. SPEECH-TO-TEXT
with tabs[1]:
    st.subheader("Speech-to-Text Transcription (Local Offline faster-whisper)")
    if proc_audio is None:
        st.info("Record via microphone or upload an audio clip above to transcribe spoken words.")
    else:
        _render_asr_results(asr_result)

    asr_eval = load_json_cached(str(METRICS_DIR / "asr_evaluation.json"))
    if asr_eval:
        st.divider()
        st.subheader("Verified ASR Benchmark (WER / CER)")
        de_rows = asr_eval.get("german_emodb_verified_transcripts", [])
        if de_rows:
            st.markdown("#### German EmoDB (Verified `db.yaml` Reference Transcripts)")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Model": r["model_size"],
                        "Mode": r["mode"],
                        "Clips": r["num_recordings"],
                        "WER": f"{r['wer']*100:.2f}%",
                        "CER": f"{r['cer']*100:.2f}%",
                        "Exact Matches": r["exact_normalized_matches"],
                        "Lang Acc": f"{r['language_accuracy']*100:.1f}%",
                    }
                    for r in de_rows
                ]),
                width="stretch",
                hide_index=True,
            )
        en_rows = asr_eval.get("english_custom_audio_no_ref_transcript", [])
        if en_rows:
            st.markdown("#### Custom English (`data/custom_audio/` — Qualitative Check, No Official Reference CSV)")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Model": r["model_size"],
                        "Mode": r["mode"],
                        "Clips": r["num_recordings"],
                        "Transcribed": r["non_empty_transcriptions"],
                        "English Lang Detected": r["english_language_detection_rate"],
                    }
                    for r in en_rows
                ]),
                width="stretch",
                hide_index=True,
            )

# 3. NEUTRAL BASELINE ANALYSIS
with tabs[2]:
    st.subheader("Strict Neutral-Only Speech Baseline Analysis")
    st.info(
        "Strict Protocol: 43 neutral train clips (5 speakers) -> 9 neutral val clips (1 speaker) -> "
        "27 unseen neutral + 204 unseen emotional test clips (4 unseen speakers). Zero emotional data used in training or threshold tuning."
    )
    if proc_audio is not None:
        st.markdown("#### Live Neutral-Only Check on Current Audio")
        _render_neutral_prediction(neutral_pred)
        st.divider()

    nb_metrics = load_json_cached(str(METRICS_DIR / "neutral_baseline_metrics.json"))
    if nb_metrics:
        m = nb_metrics["metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Neutral Recall (Specificity)", f"{m['neutral_detection_recall']*100:.2f}%")
        k2.metric("Emotional Recall (TPR)", f"{m['emotional_anomaly_detection_recall']*100:.2f}%")
        k3.metric("Balanced Accuracy", f"{m['balanced_accuracy']*100:.2f}%")
        k4.metric("F1-Score (Anomaly)", f"{m['f1_score']*100:.2f}%")

        k5, k6, k7, k8 = st.columns(4)
        k5.metric("Precision", f"{m['precision']*100:.2f}%")
        k6.metric("ROC-AUC / PR-AUC", f"{m['roc_auc']:.3f} / {m['pr_auc']:.3f}")
        k7.metric("False Positive Rate", f"{m['false_positive_rate']*100:.2f}%")
        k8.metric("False Negative Rate", f"{m['false_negative_rate']*100:.2f}%")

        c_fig, c_cm = st.columns([1.4, 1.0])
        nb_fig = FIGURES_DIR / "neutral_baseline_analysis.png"
        nb_cm = FIGURES_DIR / "confusion_neutral_baseline.png"
        if nb_fig.is_file():
            c_fig.image(str(nb_fig), caption="Neutral-Only Anomaly Score Distribution, ROC, Per-Emotion Scores & MFCC Profile")
        if nb_cm.is_file():
            c_cm.image(str(nb_cm), caption="Neutral-Only Independent Test Confusion Matrix")

        if "per_emotion_deviation" in nb_metrics:
            st.markdown("#### Per-Emotion Deviation on Unseen Test Set")
            st.dataframe(pd.DataFrame.from_dict(nb_metrics["per_emotion_deviation"], orient="index"), width="stretch")

# 4. EMOTION RECOGNITION
with tabs[3]:
    st.subheader("Supervised Multiclass Emotion Recognition (Separate Experimental Models)")
    if proc_audio is None:
        st.info("Record or upload an audio clip above to view supervised emotion classification.")
    else:
        _render_emotion_results(emotion_pred)

# 5. COMBINED PREDICTION
with tabs[4]:
    st.subheader("Combined Prediction (Decoupled Tasks)")
    if proc_audio is None:
        st.info("Record or upload an audio clip above to run Speech-to-Text, Neutral Baseline, and Optional Supervised SER.")
    else:
        col_asr, col_neu, col_ser = st.columns(3)
        with col_asr:
            st.markdown("#### 1. Speech-to-Text")
            _render_asr_results(asr_result)
        with col_neu:
            st.markdown("#### 2. Neutral-Only Baseline (Primary)")
            _render_neutral_prediction(neutral_pred)
        with col_ser:
            st.markdown("#### 3. Supervised SER (Experimental)")
            _render_emotion_results(emotion_pred)

# 6. MFCC ANALYSIS
with tabs[5]:
    st.subheader("MFCC Feature Analysis (13-Dim Static & 39-Dim MFCC + Δ + ΔΔ)")
    if proc_audio is not None:
        m13 = extract_mfcc_static_13(audio=proc_audio)
        m39 = extract_mfcc_39(audio=proc_audio)
        p39 = extract_pooled_mfcc_39(audio=proc_audio)
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames", str(m39.shape[0]))
        c2.metric("Static MFCC Dim", str(m13.shape[1]))
        c3.metric("39-Dim MFCC+Δ+ΔΔ Pooled", str(p39.shape[0]))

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
    else:
        ex_fig = FIGURES_DIR / "mfcc_39_example.png"
        if ex_fig.is_file():
            st.image(str(ex_fig), caption="Reference 39-dim MFCC Visualization (EmoDB Test Sample)")

# 7. MODEL COMPARISON
with tabs[6]:
    st.subheader("Supervised Multiclass Model Comparison (EmoDB Held-Out Test, Separate from Neutral-Only)")
    comp_csv = METRICS_DIR / "model_comparison.csv"
    if comp_csv.is_file():
        df_comp = pd.read_csv(comp_csv)
        st.dataframe(df_comp, width="stretch", hide_index=True)
        comp_png = FIGURES_DIR / "model_comparison.png"
        if comp_png.is_file():
            st.image(str(comp_png), caption="EmoDB Held-Out Test Accuracy & Macro F1 Comparison")
    else:
        st.info("Run `python -m src.evaluation.run_evaluation` to generate comparison metrics.")

# 8. TRAINING HISTORY
with tabs[7]:
    st.subheader("Training & Validation Curves")
    neural_opts = [("DNN (39-dim MFCC)", "dnn"), ("HNN (39-dim Hierarchical)", "hnn"), ("DNN-HNN Hybrid", "hybrid")]
    sel_lbl, sel_slug = st.selectbox("Select neural training curve:", options=neural_opts, format_func=lambda x: x[0])
    png = FIGURES_DIR / f"{sel_slug}_training_history.png"
    if png.is_file():
        st.image(str(png), caption=f"{sel_lbl} — Epoch-Wise Loss & Accuracy")
    cv_imgs = sorted(FIGURES_DIR.glob("classical_cv_*.png"))
    if cv_imgs:
        cols = st.columns(2)
        for i, p in enumerate(cv_imgs):
            cols[i % 2].image(str(p), caption=p.stem)
    hmm_val = FIGURES_DIR / "hmm_state_validation.png"
    if hmm_val.is_file():
        st.image(str(hmm_val), caption="HMM Hidden-State Validation Curve")

# 9. CONFUSION MATRICES
with tabs[8]:
    st.subheader("Held-Out Test Confusion Matrices & Per-Class Metrics")
    cm_files = sorted(FIGURES_DIR.glob("confusion_*.png"))
    if cm_files:
        choice = st.selectbox("Select model:", options=[p.stem.replace("confusion_", "") for p in cm_files])
        c1, c2 = st.columns(2)
        c1.image(str(FIGURES_DIR / f"confusion_{choice}.png"), caption=f"Confusion Matrix ({choice})")
        pc = FIGURES_DIR / f"per_class_{choice}.png"
        if pc.is_file():
            c2.image(str(pc), caption=f"Per-Class P/R/F1 ({choice})")

# 10. EVALUATION METRICS
with tabs[9]:
    st.subheader("Dataset Validation & Detailed Evaluation Reports")
    val_json = load_json_cached(str(METRICS_DIR / "dataset_validation.json"))
    split_json = load_json_cached(str(EXPERIMENTS_DIR / "emodb_split_manifest_summary.json"))
    if val_json and split_json:
        emo = val_json["emodb"]
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("EmoDB Total", emo["total_records"])
        d2.metric("Validation", "PASSED" if emo["is_valid"] else "CHECK")
        d3.metric("Speaker Overlaps", str(len(emo["speaker_overlaps"])))
        d4.metric("Imbalance Ratio", str(emo["imbalance_ratio_max_min"]))
        st.json(split_json["splits"])
    if selected_desc and selected_desc.metadata_path and Path(selected_desc.metadata_path).is_file():
        raw_meta = json.loads(Path(selected_desc.metadata_path).read_text(encoding="utf-8"))
        display_meta = {k: v for k, v in raw_meta.items() if k not in ("history", "cv_results", "transition_matrices")}
        st.markdown(f"#### Selected Supervised Model Metadata: `{selected_desc.display_name}`")
        st.json(display_meta)
        st.json(get_feature_metadata(selected_desc.feature_config))

# 11. AUDIO VISUALIZATION
with tabs[10]:
    st.subheader("Audio Visualizations & Voice Analysis Dashboard")
    if proc_audio is None:
        st.info("Record or upload an audio clip above to visualize original vs processed waveforms, spectrogram, and pitch contour.")
    else:
        _render_original_vs_processed_waveforms(proc_audio)
        _render_spectrogram(proc_audio)
        _render_voice_dashboard(proc_audio)

st.divider()
st.caption("Speech Emotion Recognition & Speech-to-Text | Minor Project | Electronics and Communication Engineering")
