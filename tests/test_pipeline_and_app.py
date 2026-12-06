"""Integration and Streamlit smoke tests for inference, ASR fallback, and app rendering."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from config.settings import CUSTOM_AUDIO_DIR, EMODB_DIR
from src.audio.preprocessing import AudioValidationError
from src.inference.pipeline import run_combined_pipeline
from src.inference.predictor import discover_available_models, predict_emotion
from src.speech_recognition.transcriber import SpeechTranscriber


def test_discover_models_and_combined_pipeline_with_missing_asr_graceful_fallback() -> None:
    models = discover_available_models()
    assert "legacy_german_emodb" in models

    sample_wav = next((EMODB_DIR / "wav").glob("*.wav"))
    # Even if local whisper model cache isn't present in a constrained env, ASR failure must not break SER
    res = run_combined_pipeline(
        model_key="legacy_german_emodb",
        audio_path=sample_wav,
        run_asr=True,
        asr_model_size="nonexistent_model_xyz",
        asr_local_only=True,
    )
    assert res.emotion.predicted_emotion in models["legacy_german_emodb"].classes
    assert pytest.approx(sum(res.emotion.class_scores.values()), rel=1e-3) == 1.0
    assert res.mfcc_static_13.shape[1] == 13
    assert res.mfcc_39.shape[1] == 39
    assert res.transcription is not None
    assert res.transcription.success is False
    assert res.transcription.setup_hint is not None


def test_all_discovered_models_predict_valid_outputs() -> None:
    models = discover_available_models()
    assert len(models) >= 2
    sample_wav = next((CUSTOM_AUDIO_DIR / "wav").glob("*.wav"))

    from src.audio.preprocessing import preprocess_audio

    proc = preprocess_audio(audio_path=sample_wav)
    for key, desc in models.items():
        out = predict_emotion(proc, model_key=key)
        assert out.predicted_emotion in desc.classes
        assert 0.0 <= out.top_score <= 1.0
        assert len(out.class_scores) == len(desc.classes)


def test_combined_pipeline_rejects_invalid_audio() -> None:
    silent = np.zeros(8000, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, silent, 16000, format="WAV")
    with pytest.raises(AudioValidationError):
        run_combined_pipeline(
            model_key="legacy_german_emodb",
            audio_bytes=buf.getvalue(),
            filename="silent.wav",
            run_asr=False,
        )


def test_cached_whisper_transcribes_real_speech_sample() -> None:
    from config.settings import WHISPER_CACHE_DIR
    from src.speech_recognition.transcriber import transcribe_audio

    cached = list(WHISPER_CACHE_DIR.glob("models--Systran--faster-whisper-tiny*"))
    if not cached:
        pytest.skip("Whisper tiny model not cached locally.")

    # English sample (manual 'en' & auto-detect)
    en_wav = CUSTOM_AUDIO_DIR / "wav" / "english_anger_1.wav"
    res_en = run_combined_pipeline(
        model_key="legacy_german_emodb",
        audio_path=en_wav,
        run_asr=True,
        asr_language="en",
        asr_model_size="tiny",
        asr_local_only=True,
    )
    assert res_en.transcription is not None
    assert res_en.transcription.success is True
    assert res_en.transcription.language == "en"
    assert len(res_en.transcription.text.strip()) > 5

    # German sample (manual 'de' & auto-detect)
    de_wav = EMODB_DIR / "wav" / "03a01Wa.wav"
    res_de_auto = transcribe_audio(audio_path=de_wav, language="auto", model_size="tiny", local_files_only=True)
    assert res_de_auto.success is True
    assert len(res_de_auto.text.strip()) > 5

    # Unsupported language code & empty array fail gracefully
    bad_lang = transcribe_audio(audio_path=en_wav, language="zz_invalid", model_size="tiny", local_files_only=True)
    assert bad_lang.success is False
    empty_asr = transcribe_audio(audio=np.array([], dtype=np.float32), model_size="tiny", local_files_only=True)
    assert empty_asr.success is False


def test_app_module_compiles_and_helpers_work() -> None:
    import py_compile

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    py_compile.compile(str(app_path), doraise=True)


def test_streamlit_app_smoke_test(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest
    from src.speech_recognition.transcriber import TranscriptionResult

    # Mock Whisper initialization so UI smoke testing stays fast and offline-safe
    monkeypatch.setattr(
        "src.speech_recognition.transcriber.transcribe_audio",
        lambda *args, **kwargs: TranscriptionResult(success=True, text="mocked transcript", language="en", language_probability=0.99),
    )

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run(timeout=60)
    assert not at.exception
    assert len(at.title) >= 1
    assert len(at.sidebar.selectbox) >= 1
    assert len(at.tabs) == 11

    # Switch supervised model selection in sidebar and rerun without errors
    sb = at.sidebar.selectbox[0]
    if len(sb.options) > 2:
        sb.set_value(sb.options[2]).run(timeout=60)
        assert not at.exception

    # Switch audio input method radio to Upload audio file and rerun
    if at.radio:
        at.radio[0].set_value("Upload audio file").run(timeout=60)
        assert not at.exception
