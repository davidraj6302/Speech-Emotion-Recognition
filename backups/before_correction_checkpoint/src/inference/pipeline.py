"""Combined end-to-end inference pipeline: preprocessing, independent ASR, SER, and MFCC stats."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from src.audio.preprocessing import ProcessedAudio, preprocess_audio
from src.features.mfcc_extractor import extract_mfcc_39, extract_mfcc_static_13
from src.inference.predictor import PredictionOutput, predict_emotion
from src.speech_recognition.transcriber import TranscriptionResult, transcribe_audio


@dataclass
class CombinedAnalysisResult:
    """Combined output for UI and tests keeping ASR and SER completely independent."""

    audio: ProcessedAudio
    emotion: PredictionOutput
    transcription: Optional[TranscriptionResult]
    mfcc_static_13: np.ndarray
    mfcc_39: np.ndarray


def run_combined_pipeline(
    model_key: str,
    audio_path: Optional[Union[str, Path]] = None,
    audio_bytes: Optional[bytes] = None,
    filename: str = "recording.wav",
    audio_array: Optional[np.ndarray] = None,
    sample_rate: Optional[int] = None,
    run_asr: bool = True,
    asr_language: Optional[str] = None,
    asr_model_size: str = "tiny",
    asr_local_only: bool = False,
) -> CombinedAnalysisResult:
    """Execute standardized preprocessing, emotion classification, MFCC extraction, and optional ASR."""
    proc = preprocess_audio(
        audio_path=audio_path,
        audio_bytes=audio_bytes,
        filename=filename,
        audio_array=audio_array,
        sample_rate=sample_rate,
    )

    emotion_out = predict_emotion(proc, model_key=model_key)
    mfcc_13 = extract_mfcc_static_13(audio=proc)
    mfcc_39 = extract_mfcc_39(audio=proc)

    transcription_out: Optional[TranscriptionResult] = None
    if run_asr:
        transcription_out = transcribe_audio(
            audio=proc,
            language=asr_language,
            model_size=asr_model_size,
            local_files_only=asr_local_only,
        )

    return CombinedAnalysisResult(
        audio=proc,
        emotion=emotion_out,
        transcription=transcription_out,
        mfcc_static_13=mfcc_13,
        mfcc_39=mfcc_39,
    )
