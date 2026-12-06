# Project Audit Report — Speech Emotion Recognition (SER)

**Audit Date:** 2026-11-28  
**Project Root:** `speech_emotion_complete`  
**Backup Checkpoint:** `backups/baseline_checkpoint/`

---

## 1. Existing Directory & File Structure

- **Root Scripts & App**
  - `app.py` (15,807 bytes): Streamlit web UI with sidebar model selector, microphone/file upload prediction tab, evaluation tab, and cross-language experiment tab.
  - `src_features.py` (3,437 bytes): Audio loading, preprocessing, and 893-dimensional utterance-level DSP feature extraction.
  - `dataset_utils.py` (1,825 bytes): Loaders for Berlin EmoDB (`audformat`) and custom CSV manifests (`labels.csv`).
  - `train.py` (5,916 bytes): Speaker-disjoint training/evaluation for SVM and Random Forest on EmoDB using 4-fold `GroupKFold`.
  - `train_english.py` (1,654 bytes): Leave-One-Out cross-validation and full-fit SVM on `data/custom_audio/labels.csv` (3 classes, 15 files).
  - `evaluate_custom.py` (1,324 bytes): Evaluates EmoDB `best_model.joblib` on `data/custom_audio/labels.csv`.
  - Legacy backups in root: `app_backup_before_dual_model.py`, `app_before_microphone.py`, `app_before_voice_dashboard.py`, `train_english_backup_before_3class.py`.
  - Documentation & dependencies: `README.md`, `PROJECT_FLOW.md`, `requirements.txt` (`numpy>=1.26,<2.0`, `pandas>=2.1`, `librosa>=0.10.2`, `soundfile>=0.12`, `scikit-learn>=1.4`, `joblib>=1.3`, `matplotlib>=3.8`, `seaborn>=0.13`, `streamlit>=1.36`, `audformat>=1.3`).
- **Datasets (`data/`)**
  - `data/emodb/`: Berlin Database of Emotional Speech (`audformat` v1.3.0, 535 mono 16 kHz WAV files in `wav/`, plus `db.yaml`, `db.files.csv`, `db.speaker.csv`, `db.emotion.csv`, `db.emotion.categories.train.gold_standard.csv`, `db.emotion.categories.test.gold_standard.csv`).
  - `data/custom_audio/`: 15 mono 16 kHz WAV files in `wav/` (`english_anger_1..5.wav`, `english_happiness_1..5.wav`, `english_sadness_1..5.wav`), `labels.csv`, and `labels_template.csv`.
- **Saved Models (`models/`)**
  - `models/svm.joblib` (2,168,877 bytes): EmoDB RBF SVM pipeline (`StandardScaler` + `SVC(probability=True, class_weight="balanced")`).
  - `models/random_forest.joblib` (3,607,793 bytes): EmoDB Random Forest (`class_weight="balanced"`).
  - `models/best_model.joblib` (2,168,877 bytes): Copy of `svm.joblib` (selected by highest CV macro-F1).
  - `models/metadata.json` (756 bytes): Training metadata and test metrics for EmoDB baseline.
  - `models/english_experimental_model.joblib` (131,397 bytes): 3-class English SVM pipeline (`StandardScaler` + `SVC(kernel="rbf", C=1, gamma="scale", class_weight="balanced")`, `probability=False`).
  - `models/english_experimental_model_2class_backup.joblib` (95,261 bytes): Older 2-class backup.
- **Reports (`reports/`)**
  - `reports/model_comparison.csv`: EmoDB baseline comparison table.
  - `reports/confusion_svm.png`, `reports/confusion_random_forest.png`: EmoDB test confusion matrices.
  - `reports/custom_language_evaluation.csv`: Stale 10-row output from evaluating EmoDB `best_model.joblib` on an earlier 2-class subset of `custom_audio`.

---

## 2. Existing Architecture & Working Functionality

1. **Audio & Feature Pipeline (`src_features.py`):**
   - Loads audio via `librosa.load(sr=16000, mono=True)`, replaces NaNs, trims leading/trailing silence (`top_db=30`), enforces minimum duration `0.25 s`, and peak-normalizes (`y / max(|y|)`).
   - Extracts **893 features** per utterance using `n_fft=1024`, `hop_length=256`, and 5 summary statistics per frame track (`mean`, `std`, `median`, `p10`, `p90`):
     - 40 MFCCs + 40 Δ + 40 ΔΔ = 120 × 5 = 600
     - 12 Chroma STFT = 12 × 5 = 60
     - 40 Log-Mel bands = 40 × 5 = 200
     - 5 Spectral/energy tracks (centroid, bandwidth, rolloff, ZCR, RMS) = 5 × 5 = 25
     - Pitch / F0 (`librosa.yin`, 65–400 Hz) = 5 stats + 3 variability (`p25`, `p75`, `max - min`) = 8
     - **Total:** `600 + 60 + 200 + 25 + 8 = 893` features.
2. **Streamlit Interface (`app.py`):**
   - Sidebar model switcher: `German EmoDB` vs `English Experimental`.
   - Tab 1 (`Predict`): Microphone (`st.audio_input`) or file upload (`wav/flac/mp3/ogg`), audio playback, predicted emotion, class score bar chart, waveform, STFT spectrogram, Voice Analysis Dashboard (pitch stats, RMS, dBFS, spectral centroid, ZCR, F0 contour, spectral flatness).
   - Tab 2 (`Evaluation`): Displays `reports/model_comparison.csv`, bar chart, confusion matrix PNGs, and English experiment note.
   - Tab 3 (`Language experiment`): Instructions for `evaluate_custom.py` and table view of `reports/custom_language_evaluation.csv`.

---

## 3. Existing Datasets, Class Distributions & Speaker Splits

### A. Berlin EmoDB (`data/emodb/`)
- **Total utterances:** 535 (all 16 kHz mono WAV).
- **Train split (`emotion.categories.train.gold_standard`):** 304 utterances across 6 speakers (`03`, `08`, `09`, `10`, `11`, `13`).
- **Test split (`emotion.categories.test.gold_standard`):** 231 utterances across 4 speakers (`12`, `14`, `15`, `16`).
- **Speaker overlap between Train and Test:** `0` speakers (strictly speaker-disjoint).

| Emotion | Train Count | Test Count | Total |
|---|---:|---:|---:|
| `anger` | 72 | 55 | 127 |
| `boredom` | 45 | 36 | 81 |
| `disgust` | 20 | 26 | 46 |
| `fear` | 36 | 33 | 69 |
| `happiness` | 44 | 27 | 71 |
| `neutral` | 52 | 27 | 79 |
| `sadness` | 35 | 27 | 62 |
| **Total** | **304** | **231** | **535** |

**Speaker × Emotion breakdown in EmoDB Train (critical for speaker-disjoint validation splitting):**
- Speaker `03` (49): anger 14, boredom 5, disgust 1, fear 4, happiness 7, neutral 11, sadness 7
- Speaker `08` (58): anger 12, boredom 10, **disgust 0**, fear 6, happiness 11, neutral 10, sadness 9
- Speaker `09` (43): anger 13, boredom 4, disgust 8, fear 1, happiness 4, neutral 9, sadness 4
- Speaker `10` (38): anger 10, boredom 8, disgust 1, fear 8, happiness 4, neutral 4, sadness 3
- Speaker `11` (55): anger 11, boredom 8, disgust 2, fear 10, happiness 8, neutral 9, sadness 7
- Speaker `13` (61): anger 12, boredom 10, disgust 8, fear 7, happiness 10, neutral 9, sadness 5

Note: EmoDB does **not** contain a `surprise` class; it contains `boredom` instead.

### B. Custom English Dataset (`data/custom_audio/`)
- **Total utterances:** 15 mono 16 kHz WAV files, 3 classes (`anger`: 5, `happiness`: 5, `sadness`: 5).
- **Durations:** `anger` 2.92–4.18 s, `happiness` 3.11–4.22 s, `sadness` 8.26–9.43 s.
- **Speaker metadata:** Not explicitly encoded in `labels.csv`.
- **Neutral recordings:** None in `custom_audio`. Neutral-only baseline must therefore be trained on EmoDB's `neutral` subset (52 train, 27 test) while supporting user-provided external neutral manifests.

---

## 4. Verified Baseline Metrics

Re-evaluated directly against `data/emodb` test set (`231` recordings) and `data/custom_audio/labels.csv` (`15` recordings):

| Model | Dataset / Split | Feature Dim | Accuracy | Macro Precision | Macro Recall | Macro F1 | CV / LOO Metric |
|---|---|---:|---:|---:|---:|---:|---:|
| Legacy RBF SVM (`models/svm.joblib` / `best_model.joblib`) | EmoDB Test (231, 4 unseen speakers) | 893 | **67.10%** (0.6710) | 70.12% | 62.04% | **63.03%** (0.6303) | 4-fold GroupKFold F1 = 57.53% |
| Legacy Random Forest (`models/random_forest.joblib`) | EmoDB Test (231, 4 unseen speakers) | 893 | **58.44%** (0.5844) | 62.93% | 53.42% | **52.78%** (0.5278) | 4-fold GroupKFold F1 = 52.86% |
| English Experimental SVM (`models/english_experimental_model.joblib`) | Custom English (15, 3 classes) | 893 | — (in-sample fit) | — | — | — | Leave-One-Out Acc = **93.33%** (14/15) |

All reference numbers in the project prompt were verified directly against saved artifacts and actual execution.

---

## 5. Problems, Bugs, Missing Components, and Risks

1. **Stale UI & Report State:**
   - `app.py` hardcodes "10 recordings from two emotion classes" and "90% (9 out of 10)" for the English model, even though `labels.csv` and `english_experimental_model.joblib` were updated to 15 recordings / 3 classes / 93.33% LOO.
   - `reports/custom_language_evaluation.csv` only contains 10 rows (all predicted as `boredom` by the EmoDB SVM) and uses column `true_emotion` while `app.py` checks `{"emotion", "predicted_emotion"}`.
2. **Missing Probability Outputs on English Model:**
   - `train_english.py` builds `SVC(..., probability=False)`, so `hasattr(model, "predict_proba")` is `False` in `app.py`, causing a single-bar 100.0% output instead of class scores.
3. **Preprocessing Consistency Risk:**
   - `app.py` plots waveform, spectrogram, and Voice Analysis Dashboard metrics on raw loaded audio, while `src_features.py` trims silence (`top_db=30`) and peak-normalizes before feature extraction.
4. **Confounding & Small Sample Size in Custom English Data:**
   - `sadness` recordings are ~2.5× longer (8.3–9.4 s) than `anger`/`happiness` (2.9–4.2 s), and there is no speaker separation metadata; LOO accuracy on 15 clips is purely exploratory.
5. **Missing Research Components & Dependencies:**
   - Missing 13-dim static MFCC and 39-dim MFCC+Δ+ΔΔ extractors and feature metadata.
   - Missing dedicated speaker-disjoint validation split (train/val/test) for neural training, early stopping, and score calibration.
   - Missing Neutral-only baseline, HMM sequence model, DNN, Hierarchical Neural Network (HNN), and DNN-HNN hybrid.
   - Missing local Speech-to-Text integration.
   - Missing `torch`, `hmmlearn`, `faster-whisper`, and `pytest` in `.venv`.
   - No unit, integration, or Streamlit smoke tests.

---

## 6. Proposed Upgrade Architecture & Planned Files

- **Configuration (`config/`):** `settings.py`, `emotion_labels.py`.
- **Reusable Modules (`src/`):**
  - `src/audio/`: `loader.py`, `preprocessing.py`, `recording.py`
  - `src/features/`: `mfcc_extractor.py` (13-dim static, 39-dim MFCC+Δ+ΔΔ, plus legacy 893-dim wrapper), `feature_statistics.py`
  - `src/datasets/`: `manager.py`, `validation.py`
  - `src/models/`: `svm_model.py`, `random_forest_model.py`, `hmm_model.py`, `dnn_model.py`, `hnn_model.py`, `hybrid_model.py`, `neutral_baseline.py`
  - `src/speech_recognition/`: `transcriber.py`
  - `src/training/`: `validate_dataset.py`, `train_classical.py`, `train_neutral.py`, `train_hmm.py`, `train_dnn.py`, `train_hnn.py`, `train_hybrid.py`, `run_all.py`
  - `src/evaluation/`: `metrics.py`, `confusion_matrix.py`, `visualizations.py`, `model_comparison.py`, `run_evaluation.py`
  - `src/inference/`: `predictor.py`, `pipeline.py`
- **Artifacts & Outputs:**
  - `models/new_models/` (all new models, scalers, configs, metadata — legacy models in `models/` untouched).
  - `experiments/` (split manifests, random seeds, training histories).
  - `reports/figures/` and `reports/metrics/` (`model_comparison.csv`, `model_comparison.json`, `neutral_baseline_metrics.json`, `model_evaluation.md`, `implementation_summary.md`).
- **Tests (`tests/`):** Unit, integration, and Streamlit smoke tests via `pytest`.
- **UI (`app.py`):** Upgraded in-place preserving existing recording/upload/visualization/model-selection workflows while adding the 11 structured sections/tabs and speech-to-text integration.
