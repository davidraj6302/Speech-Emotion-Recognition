"""Unit tests for audio loading, preprocessing, and 13/39/893-dim MFCC extraction."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio.loader import AudioLoadError, load_audio_bytes, load_audio_file
from src.audio.preprocessing import AudioValidationError, preprocess_audio
from src.features.mfcc_extractor import (
    extract_legacy_893,
    extract_mfcc_39,
    extract_mfcc_static_13,
    extract_pooled_mfcc_39,
    extract_pooled_static_13,
    get_feature_metadata,
)


def _sine_wave(freq: float = 220.0, dur: float = 1.0, sr: int = 16000, amp: float = 0.4) -> np.ndarray:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_audio_file_loading_mono_resample_trim_normalize(tmp_path: Path) -> None:
    sr_in = 44100
    tone = _sine_wave(freq=250.0, dur=0.8, sr=sr_in, amp=0.25)
    silence = np.zeros(int(0.3 * sr_in), dtype=np.float32)
    stereo = np.stack([np.concatenate([silence, tone, silence]), np.concatenate([silence, tone * 0.5, silence])], axis=1)

    wav_path = tmp_path / "stereo_44k.wav"
    sf.write(str(wav_path), stereo, sr_in)

    raw_sig, raw_sr, work_sig, work_sr = load_audio_file(wav_path, target_sr=16000, mono=True)
    assert raw_sr == 44100
    assert raw_sig.ndim == 2
    assert work_sr == 16000
    assert work_sig.ndim == 1

    proc = preprocess_audio(audio_path=wav_path)
    assert proc.sample_rate == 16000
    assert proc.raw_sample_rate == 44100
    assert proc.was_trimmed is True
    assert proc.duration_sec < proc.raw_duration_sec
    assert np.isclose(np.max(np.abs(proc.signal)), 1.0, atol=1e-4)
    assert np.all(np.isfinite(proc.signal))


def test_audio_bytes_loading_and_invalid_inputs(tmp_path: Path) -> None:
    sig = _sine_wave(dur=0.6, sr=16000, amp=0.5)
    buf = io.BytesIO()
    sf.write(buf, sig, 16000, format="WAV")
    proc = preprocess_audio(audio_bytes=buf.getvalue(), filename="clip.wav")
    assert proc.sample_rate == 16000
    assert proc.duration_sec >= 0.25

    # Empty bytes
    with pytest.raises(AudioLoadError):
        load_audio_bytes(b"", filename="empty.wav")

    # Corrupt file
    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"not_a_real_audio_file")
    with pytest.raises(AudioLoadError):
        load_audio_file(bad)

    # Silent audio
    silent = np.zeros(16000, dtype=np.float32)
    with pytest.raises(AudioValidationError):
        preprocess_audio(audio_array=silent, sample_rate=16000)

    # Too short audio
    short = _sine_wave(dur=0.10, sr=16000)
    with pytest.raises(AudioValidationError):
        preprocess_audio(audio_array=short, sample_rate=16000)

    # All-NaN audio
    nan_sig = np.full(8000, np.nan, dtype=np.float32)
    with pytest.raises(AudioValidationError):
        preprocess_audio(audio_array=nan_sig, sample_rate=16000)


def test_flac_ogg_and_mp3_decoding(tmp_path: Path) -> None:
    import av

    sig = _sine_wave(freq=240.0, dur=0.7, sr=16000, amp=0.45)

    # FLAC & OGG via soundfile
    flac_path = tmp_path / "tone.flac"
    sf.write(str(flac_path), sig, 16000, format="FLAC")
    proc_flac = preprocess_audio(audio_path=flac_path)
    assert proc_flac.sample_rate == 16000
    assert proc_flac.asr_signal is not None

    ogg_path = tmp_path / "tone.ogg"
    sf.write(str(ogg_path), sig, 16000, format="OGG")
    proc_ogg = preprocess_audio(audio_path=ogg_path)
    assert proc_ogg.sample_rate == 16000

    # MP3 via PyAV (ensures MP3 & browser container fallback work without external ffmpeg binary)
    mp3_path = tmp_path / "tone.mp3"
    with av.open(str(mp3_path), mode="w") as container:
        stream = container.add_stream("mp3", rate=16000)
        frame_size = 1152
        for start in range(0, len(sig), frame_size):
            chunk = sig[start : start + frame_size]
            if len(chunk) < frame_size:
                chunk = np.pad(chunk, (0, frame_size - len(chunk)))
            af = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
            af.sample_rate = 16000
            for pkt in stream.encode(af):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)

    proc_mp3 = preprocess_audio(audio_path=mp3_path)
    assert proc_mp3.sample_rate == 16000
    assert proc_mp3.duration_sec >= 0.25


def test_mfcc_static_13_and_39_dimensions_and_consistency() -> None:
    sig = _sine_wave(freq=220.0, dur=1.2, sr=16000, amp=0.5)
    proc = preprocess_audio(audio_array=sig, sample_rate=16000)

    m13_a = extract_mfcc_static_13(audio=proc)
    m13_b = extract_mfcc_static_13(audio=proc)
    assert m13_a.ndim == 2
    assert m13_a.shape[1] == 13
    assert m13_a.shape == m13_b.shape
    assert np.all(np.isfinite(m13_a))

    m39_a = extract_mfcc_39(audio=proc)
    m39_b = extract_mfcc_39(audio=proc)
    assert m39_a.ndim == 2
    assert m39_a.shape[1] == 39
    assert m39_a.shape == m39_b.shape
    assert m39_a.shape[0] == m13_a.shape[0]
    assert np.all(np.isfinite(m39_a))
    # First 13 columns of 39-dim MFCC must match static 13-dim MFCC exactly
    assert np.allclose(m39_a[:, :13], m13_a, atol=1e-5)

    p13 = extract_pooled_static_13(audio=proc)
    p39 = extract_pooled_mfcc_39(audio=proc)
    assert p13.shape == (65,)
    assert p39.shape == (195,)
    assert np.all(np.isfinite(p13))
    assert np.all(np.isfinite(p39))


def test_short_audio_delta_safety_and_legacy_893_preserved() -> None:
    # Minimum valid length (0.26 s) -> ensures safe delta computation on short frames
    short_sig = _sine_wave(freq=300.0, dur=0.26, sr=16000, amp=0.5)
    proc = preprocess_audio(audio_array=short_sig, sample_rate=16000)
    m39 = extract_mfcc_39(audio=proc)
    assert m39.shape[1] == 39
    assert np.all(np.isfinite(m39))

    # Legacy 893-dim extractor must remain 893-dim
    feat893 = extract_legacy_893(audio=proc)
    assert feat893.shape == (893,)
    assert np.all(np.isfinite(feat893))

    meta13 = get_feature_metadata("mfcc_static_13")
    meta39 = get_feature_metadata("mfcc_39")
    assert meta13["frame_dim"] == 13
    assert meta39["frame_dim"] == 39
