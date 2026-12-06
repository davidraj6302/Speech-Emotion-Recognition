"""Local offline Speech-to-Text engine using faster-whisper, completely decoupled from SER."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from config.settings import STT_CONFIG, WHISPER_CACHE_DIR
from src.audio.preprocessing import ProcessedAudio

SUPPORTED_WHISPER_LANGUAGES: Dict[str, str] = {
    "auto": "Auto-detect",
    "en": "English (en)",
    "de": "German (de)",
    "te": "Telugu (te)",
    "hi": "Hindi (hi)",
    "fr": "French (fr)",
    "es": "Spanish (es)",
}


@dataclass
class TranscriptionResult:
    """Structured result returned by the local speech recognizer."""

    success: bool
    text: str
    language: Optional[str] = None
    language_probability: Optional[float] = None
    language_uncertain: bool = False
    language_note: Optional[str] = None
    segments: Optional[List[Dict[str, Any]]] = None
    model_size: str = STT_CONFIG["default_model_size"]
    backend: str = STT_CONFIG["backend"]
    error: Optional[str] = None
    setup_hint: Optional[str] = None


class SpeechTranscriber:
    """Wrapper around faster-whisper with local model caching and anti-hallucination settings."""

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

    def is_model_cached(self) -> bool:
        """Check whether the requested faster-whisper model already exists in cache_dir."""
        pattern = f"models--Systran--faster-whisper-{self.model_size}*"
        for d in self.cache_dir.glob(pattern):
            if any(d.rglob("model.bin")):
                return True
        return False

    def _load_model(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        use_local_only = self.local_files_only or self.is_model_cached()
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
            download_root=str(self.cache_dir),
            local_files_only=use_local_only,
        )
        return self._model

    def transcribe(
        self,
        audio: Optional[Union[ProcessedAudio, np.ndarray]] = None,
        audio_path: Optional[Union[str, Path]] = None,
        language: Optional[str] = None,
        beam_size: int = 5,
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
                    f"{self.cache_dir}, or switch to a cached model size."
                ),
            )

        try:
            lang_clean = None
            if language is not None:
                cand = str(language).strip().lower()
                if cand and cand != "auto":
                    if cand not in SUPPORTED_WHISPER_LANGUAGES:
                        return TranscriptionResult(
                            success=False,
                            text="",
                            model_size=self.model_size,
                            error=f"Unsupported Whisper language code: {language!r}.",
                        )
                    lang_clean = cand

            duration_sec = 0.0
            if isinstance(audio, ProcessedAudio):
                # Prefer untrimmed 16 kHz mono signal to preserve word beginnings/endings
                sig = audio.asr_signal if audio.asr_signal is not None else audio.signal
                input_source = np.asarray(sig, dtype=np.float32)
                duration_sec = len(input_source) / float(audio.sample_rate or 16000)
            elif audio is not None:
                input_source = np.nan_to_num(np.asarray(audio, dtype=np.float32).squeeze())
                if input_source.ndim != 1 or input_source.size == 0:
                    return TranscriptionResult(
                        success=False,
                        text="",
                        model_size=self.model_size,
                        error="Audio array for transcription is empty or invalid.",
                    )
                duration_sec = len(input_source) / 16000.0
            elif audio_path is not None:
                p = Path(audio_path)
                if not p.is_file() or p.stat().st_size == 0:
                    return TranscriptionResult(
                        success=False,
                        text="",
                        model_size=self.model_size,
                        error=f"Audio file for transcription is missing or empty: {p}",
                    )
                # Decode via our unified loader (avoids faster-whisper/PyAV19 metadata_errors incompatibility)
                from src.audio.loader import load_audio_file

                _, _, loaded_16k, _ = load_audio_file(p, target_sr=16000, mono=True)
                input_source = np.asarray(loaded_16k, dtype=np.float32)
                duration_sec = len(input_source) / 16000.0
            else:
                return TranscriptionResult(
                    success=False,
                    text="",
                    model_size=self.model_size,
                    error="No audio input provided to transcriber.",
                )

            # Use gentle VAD only on longer recordings (>15 s) so short clips never lose endings
            use_vad = duration_sec > 15.0
            vad_params = {"min_silence_duration_ms": 600, "speech_pad_ms": 300} if use_vad else None

            segments_gen, info = model.transcribe(
                input_source,
                language=lang_clean,
                beam_size=int(beam_size),
                best_of=5,
                temperature=(0.0, 0.2, 0.4),
                condition_on_previous_text=False,
                compression_ratio_threshold=2.4,
                no_speech_threshold=0.6,
                vad_filter=use_vad,
                vad_parameters=vad_params,
            )

            seg_list: List[Dict[str, Any]] = []
            text_parts: List[str] = []
            prev_norm = ""
            for seg in segments_gen:
                t = seg.text.strip()
                if not t:
                    continue
                norm = t.lower()
                # Suppress immediate duplicate hallucinated segments
                if norm == prev_norm and len(norm) > 8:
                    continue
                prev_norm = norm
                text_parts.append(t)
                seg_list.append(
                    {
                        "start": round(float(seg.start), 2),
                        "end": round(float(seg.end), 2),
                        "text": t,
                    }
                )

            full_text = " ".join(text_parts).strip()
            det_lang = getattr(info, "language", lang_clean)
            det_prob = float(getattr(info, "language_probability", 1.0 if lang_clean else 0.0))

            uncertain = bool(lang_clean is None and det_prob < 0.70)
            lang_note = None
            if uncertain:
                lang_note = (
                    f"Language auto-detection confidence is low ({det_lang}: {det_prob * 100:.1f}%). "
                    "Consider selecting the spoken language manually for higher accuracy."
                )

            return TranscriptionResult(
                success=True,
                text=full_text,
                language=det_lang,
                language_probability=det_prob,
                language_uncertain=uncertain,
                language_note=lang_note,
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
    beam_size: int = 5,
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
        beam_size=beam_size,
    )
