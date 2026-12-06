"""ASR evaluation (WER, CER, language detection accuracy) using verified reference transcripts."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd
import yaml

from config.settings import CUSTOM_AUDIO_CSV, EMODB_DIR, METRICS_DIR, ensure_project_dirs
from src.audio.preprocessing import preprocess_audio
from src.datasets.manager import load_custom_english_records, load_emodb_records
from src.speech_recognition.transcriber import SpeechTranscriber


def _normalize_text(text: str) -> str:
    """Normalize punctuation and casing cleanly without altering lexical words."""
    t = text.lower().strip()
    t = re.sub(r"[^\w\säöüß]", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _edit_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    n, m = len(seq_a), len(seq_b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def compute_wer_cer(reference: str, hypothesis: str) -> Tuple[float, float, int, int, int, int]:
    """Compute WER and CER (and raw edit/length counts) on normalized transcripts."""
    ref_norm = _normalize_text(reference)
    hyp_norm = _normalize_text(hypothesis)

    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    w_edits = _edit_distance(ref_words, hyp_words)
    w_len = max(1, len(ref_words))

    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)
    c_edits = _edit_distance(ref_chars, hyp_chars)
    c_len = max(1, len(ref_chars))

    return w_edits / w_len, c_edits / c_len, w_edits, len(ref_words), c_edits, len(ref_chars)


def load_emodb_reference_transcripts() -> Dict[str, str]:
    """Map EmoDB file stem (e.g. '03a01Fa') to exact verified German reference sentence from db.yaml."""
    db_yaml = yaml.safe_load((EMODB_DIR / "db.yaml").read_text(encoding="utf-8"))
    sent_map = db_yaml["schemes"]["transcription"]["labels"]
    files_df = pd.read_csv(EMODB_DIR / "db.files.csv")
    mapping: Dict[str, str] = {}
    for _, row in files_df.iterrows():
        stem = Path(str(row["file"])).stem
        code = str(row["transcription"]).strip()
        if code in sent_map:
            mapping[stem] = str(sent_map[code])
    return mapping


def evaluate_german_emodb_asr(
    model_sizes: Sequence[str] = ("tiny", "small"),
    max_samples: int = 30,
) -> List[Dict[str, Any]]:
    """Evaluate faster-whisper on speaker-disjoint EmoDB test clips with verified German transcripts."""
    ref_map = load_emodb_reference_transcripts()
    emodb_recs = [r for r in load_emodb_records() if r.split == "test"]
    # Balanced sample across the 10 EmoDB sentences and emotions from held-out test speakers
    step = max(1, len(emodb_recs) // max_samples)
    eval_recs = emodb_recs[::step][:max_samples]

    summaries: List[Dict[str, Any]] = []
    for msize in model_sizes:
        transcriber = SpeechTranscriber(model_size=msize)
        for mode_label, lang_arg in [("auto_detect", None), ("manual_de", "de")]:
            total_w_edits = 0
            total_w_ref = 0
            total_c_edits = 0
            total_c_ref = 0
            exact_matches = 0
            failed = 0
            lang_correct = 0
            rows = []

            for rec in eval_recs:
                stem = Path(rec.filepath).stem
                ref_text = ref_map[stem]
                proc = preprocess_audio(audio_path=rec.filepath)
                res = transcriber.transcribe(audio=proc, language=lang_arg)
                if not res.success:
                    failed += 1
                    continue
                if res.language == "de":
                    lang_correct += 1
                wer_i, cer_i, we, wl, ce, cl = compute_wer_cer(ref_text, res.text)
                total_w_edits += we
                total_w_ref += wl
                total_c_edits += ce
                total_c_ref += cl
                if we == 0:
                    exact_matches += 1
                rows.append({
                    "file": Path(rec.filepath).name,
                    "emotion": rec.emotion,
                    "reference": ref_text,
                    "hypothesis": res.text,
                    "detected_language": res.language,
                    "wer": round(wer_i, 4),
                    "cer": round(cer_i, 4),
                })

            n_ok = len(eval_recs) - failed
            summary = {
                "dataset": "Berlin EmoDB (German held-out test subset)",
                "model_size": msize,
                "mode": mode_label,
                "num_recordings": len(eval_recs),
                "transcribed_ok": n_ok,
                "failed": failed,
                "exact_normalized_matches": exact_matches,
                "wer": round(total_w_edits / max(1, total_w_ref), 4),
                "cer": round(total_c_edits / max(1, total_c_ref), 4),
                "language_accuracy": round(lang_correct / max(1, n_ok), 4),
                "sample_rows": rows[:10],
            }
            summaries.append(summary)
            print(
                f"German EmoDB [{msize} | {mode_label}]: "
                f"WER={summary['wer']*100:.2f}%, CER={summary['cer']*100:.2f}%, "
                f"Exact={exact_matches}/{len(eval_recs)}, LangAcc={summary['language_accuracy']*100:.1f}%",
                flush=True,
            )
    return summaries


def evaluate_english_custom_asr(model_sizes: Sequence[str] = ("tiny", "small")) -> List[Dict[str, Any]]:
    """Run English ASR across all 15 custom_audio recordings (auto vs manual 'en').

    Note: data/custom_audio/ has no official reference transcript file; therefore this reports
    recognized text, failure counts, and language detection consistency without fabricating WER/CER.
    """
    if not CUSTOM_AUDIO_CSV.is_file():
        return []
    recs = load_custom_english_records(CUSTOM_AUDIO_CSV)
    summaries: List[Dict[str, Any]] = []
    for msize in model_sizes:
        transcriber = SpeechTranscriber(model_size=msize)
        for mode_label, lang_arg in [("auto_detect", None), ("manual_en", "en")]:
            ok = 0
            failed = 0
            lang_en = 0
            samples = []
            for rec in recs:
                proc = preprocess_audio(audio_path=rec.filepath)
                res = transcriber.transcribe(audio=proc, language=lang_arg)
                if not res.success or not res.text.strip():
                    failed += 1
                else:
                    ok += 1
                    if res.language == "en":
                        lang_en += 1
                samples.append({
                    "file": Path(rec.filepath).name,
                    "emotion": rec.emotion,
                    "hypothesis": res.text,
                    "detected_language": res.language,
                    "language_prob": round(float(res.language_probability or 0.0), 3),
                })
            summaries.append({
                "dataset": "Custom English (data/custom_audio)",
                "model_size": msize,
                "mode": mode_label,
                "num_recordings": len(recs),
                "non_empty_transcriptions": ok,
                "failed_or_empty": failed,
                "english_language_detection_rate": round(lang_en / max(1, len(recs)), 4),
                "samples": samples,
            })
            print(
                f"Custom English [{msize} | {mode_label}]: "
                f"NonEmpty={ok}/{len(recs)}, EnLangRate={lang_en}/{len(recs)}",
                flush=True,
            )
    return summaries


def main() -> int:
    ensure_project_dirs()
    print("Evaluating faster-whisper ASR (tiny vs small; auto-detect vs manual language)...", flush=True)
    de_results = evaluate_german_emodb_asr(model_sizes=("tiny", "small"), max_samples=20)
    en_results = evaluate_english_custom_asr(model_sizes=("tiny", "small"))

    payload = {
        "german_emodb_verified_transcripts": de_results,
        "english_custom_audio_no_ref_transcript": en_results,
    }
    out_path = METRICS_DIR / "asr_evaluation.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved ASR evaluation metrics to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
