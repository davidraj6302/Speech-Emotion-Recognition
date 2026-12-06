"""Dataset loaders and speaker-independent split manifest management."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import audformat
import pandas as pd

from config.emotion_labels import describe_class_coverage, normalize_emotion_label
from config.settings import (
    CUSTOM_AUDIO_CSV,
    EMODB_DIR,
    EMODB_VAL_SPEAKERS,
    EXPERIMENTS_DIR,
    NEUTRAL_EXTRA_DIR,
    RANDOM_SEED,
)
from dataset_utils import TEST_TABLE, TRAIN_TABLE, locate_audio


@dataclass
class SampleRecord:
    """Single audio sample with normalized emotion label, speaker ID, and split."""

    sample_id: str
    filepath: str
    raw_label: str
    emotion: str
    speaker_id: str
    dataset: str
    language: str
    split: str


def load_emodb_records(
    data_root: Path = EMODB_DIR,
    val_speakers: Sequence[str] = EMODB_VAL_SPEAKERS,
) -> List[SampleRecord]:
    """Load Berlin EmoDB with speaker-disjoint train / val / test splits.

    Official EmoDB test speakers (12, 14, 15, 16) remain strictly held-out as 'test'.
    Official EmoDB train speakers (03, 08, 09, 10, 11, 13) are split by speaker into
    'train' and 'val' (default val speaker '13' has all 7 classes with >=5 samples each).
    """
    root = Path(data_root).resolve()
    db = audformat.Database.load(root)

    val_set = {str(s).zfill(2) for s in val_speakers}
    records: List[SampleRecord] = []

    for table_name, base_split in ((TRAIN_TABLE, "train"), (TEST_TABLE, "test")):
        if table_name not in db:
            raise ValueError(f"Missing table {table_name} in {root}")
        frame = db[table_name].get()
        for rel, row in frame.iterrows():
            audio_path = locate_audio(root, rel)
            if audio_path is None:
                # Keep missing path visible to validation if needed, or raise on missing
                resolved_path = str((root / str(rel)).resolve())
            else:
                resolved_path = str(audio_path.resolve())

            raw_label = str(row["emotion"]).strip().lower()
            unified_label = normalize_emotion_label(raw_label)
            speaker_id = Path(resolved_path).stem[:2]

            split = base_split
            if base_split == "train" and speaker_id in val_set:
                split = "val"

            records.append(
                SampleRecord(
                    sample_id=Path(resolved_path).stem,
                    filepath=resolved_path,
                    raw_label=raw_label,
                    emotion=unified_label,
                    speaker_id=speaker_id,
                    dataset="emodb",
                    language="deu",
                    split=split,
                )
            )

    return records


def load_custom_english_records(csv_path: Path = CUSTOM_AUDIO_CSV) -> List[SampleRecord]:
    """Load the custom English experimental manifest without fabricating speakers."""
    manifest = Path(csv_path).resolve()
    df = pd.read_csv(manifest)
    if not {"filepath", "emotion"}.issubset(df.columns):
        raise ValueError(f"Manifest {manifest} must contain 'filepath' and 'emotion' columns.")

    records: List[SampleRecord] = []
    for idx, row in df.iterrows():
        p = Path(str(row["filepath"]))
        if not p.is_absolute():
            p = (manifest.parent / p).resolve()
        raw_label = str(row["emotion"]).strip().lower()
        unified = normalize_emotion_label(raw_label)
        speaker_id = (
            str(row["speaker_id"]).strip()
            if "speaker_id" in df.columns and pd.notna(row["speaker_id"])
            else "unknown"
        )
        records.append(
            SampleRecord(
                sample_id=f"custom_en_{idx:03d}_{p.stem}",
                filepath=str(p),
                raw_label=raw_label,
                emotion=unified,
                speaker_id=speaker_id,
                dataset="custom_english",
                language="eng",
                split="experimental_loo",
            )
        )
    return records


def load_neutral_dataset(
    emodb_dir: Path = EMODB_DIR,
    extra_neutral_dir: Optional[Path] = NEUTRAL_EXTRA_DIR,
) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    """Load neutral-labelled and emotional-labelled recordings for the Neutral Baseline.

    Returns:
        (neutral_records, emotional_records)
        Uses EmoDB neutral speech (train/val/test speaker-disjoint) plus any optional
        user-provided neutral recordings placed in data/neutral_speech/.
    """
    emodb_records = load_emodb_records(emodb_dir)
    neutral_records = [r for r in emodb_records if r.emotion == "Neutral"]
    emotional_records = [r for r in emodb_records if r.emotion != "Neutral"]

    if extra_neutral_dir is not None and Path(extra_neutral_dir).exists():
        extra_dir = Path(extra_neutral_dir)
        csv_file = extra_dir / "labels.csv"
        if csv_file.is_file():
            df = pd.read_csv(csv_file)
            for idx, row in df.iterrows():
                p = Path(str(row["filepath"]))
                if not p.is_absolute():
                    p = (extra_dir / p).resolve()
                raw_label = str(row.get("emotion", "neutral")).strip().lower()
                unified = normalize_emotion_label(raw_label)
                if unified == "Neutral":
                    neutral_records.append(
                        SampleRecord(
                            sample_id=f"extra_neu_{idx:03d}_{p.stem}",
                            filepath=str(p),
                            raw_label=raw_label,
                            emotion="Neutral",
                            speaker_id=str(row.get("speaker_id", "extra_unknown")),
                            dataset="neutral_extra",
                            language=str(row.get("language", "unknown")),
                            split=str(row.get("split", "train")),
                        )
                    )
        else:
            for idx, wav_path in enumerate(sorted(extra_dir.rglob("*.wav"))):
                neutral_records.append(
                    SampleRecord(
                        sample_id=f"extra_neu_{idx:03d}_{wav_path.stem}",
                        filepath=str(wav_path.resolve()),
                        raw_label="neutral",
                        emotion="Neutral",
                        speaker_id="extra_unknown",
                        dataset="neutral_extra",
                        language="unknown",
                        split="train",
                    )
                )

    return neutral_records, emotional_records


def records_to_dataframe(records: Sequence[SampleRecord]) -> pd.DataFrame:
    """Convert SampleRecord sequence to a DataFrame."""
    return pd.DataFrame([asdict(r) for r in records])


def save_split_manifest(
    records: Sequence[SampleRecord],
    manifest_name: str = "emodb_split_manifest",
    output_dir: Path = EXPERIMENTS_DIR,
) -> Tuple[Path, Path]:
    """Save CSV split manifest and JSON split summary with random seed."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = records_to_dataframe(records)

    csv_path = out_dir / f"{manifest_name}.csv"
    df.to_csv(csv_path, index=False)

    split_summary: Dict[str, object] = {
        "manifest_name": manifest_name,
        "random_seed": RANDOM_SEED,
        "total_samples": int(len(df)),
        "class_coverage": describe_class_coverage(df["emotion"].tolist()) if not df.empty else {},
        "splits": {},
    }

    for split_name, grp in df.groupby("split"):
        split_summary["splits"][str(split_name)] = {
            "count": int(len(grp)),
            "speakers": sorted(grp["speaker_id"].astype(str).unique().tolist()),
            "class_counts": grp["emotion"].value_counts().sort_index().to_dict(),
        }

    json_path = out_dir / f"{manifest_name}_summary.json"
    json_path.write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
    return csv_path, json_path
