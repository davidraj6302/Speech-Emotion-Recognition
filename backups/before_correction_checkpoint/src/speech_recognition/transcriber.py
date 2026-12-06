"""Local offline Speech-to-Text engine using faster-whisper, completely decoupled from SER."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

from config.settings import STT_CONFIG, WHISPER_CACHE_DIR
from src.audio.preprocessing import ProcessedAudio


@dataclass
class TranscriptionResult:
    """Structured result returned by the local speech recognizer."""

    success: bool
    text: str
    language: Optional[str] = None
    language_probability: Optional[float] = None
    segments: Optional[List[Dict[str, Any]]] = None
    model_size: str = STT_CONFIG["default_model_size"]
    backend: str = STT_CONFIG["backend"]
    error: Optional[str] = None
    setup_hint: Optional[str] = None


class SpeechTranscriber:
    """Wrapper around faster-whisper with local model caching and graceful degradation."""

    def __init__(
        self,
        model_size: str = STT_CONFIG["default_model_size"],
        device: str = STT_CONFIG["device"],
        compute_type: str = STT_CONFIG["compute_type"],
        cache_dir: Union[str, Path] = WHISPER_CACHE_DIR,
        local_files_only: bool = False,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.local_files_only = local_files_only
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
            download_root=str(self.cache_dir),
            local_files_only=self.local_files_only,
        )
        return self._model

    def transcribe(
        self,
        audio: Optional[Union[ProcessedAudio, np.ndarray]] = None,
        audio_path: Optional[Union[str, Path]] = None,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe audio into text independently of emotion classification."""
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return TranscriptionResult(
                success=False,
                text="",
                model_size=self.model_size,
                error="faster-whisper is not installed in the active environment.",
                setup_hint="Install with: pip install faster-whisper",
            )

        try:
            model = self._load_model()
        except Exception as exc:
            return TranscriptionResult(
                success=False,
                text="",
                model_size=self.model_size,
                error=f"Whisper model '{self.model_size}' could not be loaded: {exc}",
                setup_hint=(
                    f"Ensure internet access once to download '{self.model_size}' into "
                    f"{self.cache_dir}, or place cached model files there."
                ),
            )

        try:
            lang_arg = None if (language is None or str(language).lower() in ("auto", "")) else str(language)

            if isinstance(audio, ProcessedAudio):
                # faster-whisper expects 16 kHz mono float32 waveform
                input_source = np.asarray(audio.signal, dtype=np.float32)
            elif audio is not None:
                input_source = np.asarray(audio, dtype=np.float32)
            elif audio_path is not None:
                input_source = str(audio_path)
            else:
                return TranscriptionResult(
                    success=False,
                    text="",
                    model_size=self.model_size,
                    error="No audio input provided to transcriber.",
                )

            segments_gen, info = model.transcribe(
                input_source,
                language=lang_arg,
                beam_size=5,
                vad_filter=False,
            )
            seg_list = []
            text_parts = []
            for seg in segments_gen:
                t = seg.text.strip()
                if t:
                    text_parts.append(t)
                seg_list.append(
                    {
                        "start": round(float(seg.start), 2),
                        "end": round(float(seg.end), 2),
                        "text": t,
                    }
                )

            full_text = " ".join(text_parts).strip()
            return TranscriptionResult(
                success=True,
                text=full_text,
                language=getattr(info, "language", lang_arg),
                language_probability=float(getattr(info, "language_probability", 0.0)),
                segments=seg_list,
                model_size=self.model_size,
            )
        except Exception as exc:
            return TranscriptionResult(
                success=False,
                text="",
                model_size=self.model_size,
                error=f"Transcription failed: {exc}",
            )


_TRANSCRIBER_CACHE: Dict[str, SpeechTranscriber] = {}


def transcribe_audio(
    audio: Optional[Union[ProcessedAudio, np.ndarray]] = None,
    audio_path: Optional[Union[str, Path]] = None,
    language: Optional[str] = None,
    model_size: str = STT_CONFIG["default_model_size"],
    local_files_only: bool = False,
) -> TranscriptionResult:
    """Convenience function caching the loaded Whisper model per model_size."""
    cache_key = f"{model_size}:{local_files_only}"
    if cache_key not in _TRANSCRIBER_CACHE:
        _TRANSCRIBER_CACHE[cache_key] = SpeechTranscriber(
            model_size=model_size,
            local_files_only=local_files_only,
        )
    return _TRANSCRIBER_CACHE[cache_key].transcribe(
        audio=audio,
        audio_path=audio_path,
        language=language,
    )
