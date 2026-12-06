"""Offline speech-to-text transcription module (independent of emotion classification)."""

from src.speech_recognition.transcriber import (
    TranscriptionResult,
    SpeechTranscriber,
    transcribe_audio,
)

__all__ = [
    "TranscriptionResult",
    "SpeechTranscriber",
    "transcribe_audio",
]
