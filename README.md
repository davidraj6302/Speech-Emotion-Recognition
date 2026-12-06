# Speech Recognition & Strict Neutral-Only Speech Emotion Analysis System

A research-oriented **Speech Recognition**, **Strict Neutral-Only Anomaly Detection**, and **Experimental Supervised Speech Emotion Classification** system built on the existing Berlin EmoDB & Custom English SER project.

---

## 1. Project Overview & System Architecture

The application strictly separates **three independent tasks**:

1. **Primary Prediction System — Strict Neutral-Only Baseline (`src/models/neutral_baseline.py`):**
   - Trained **exclusively on neutral speech recordings** (`43` training clips, `9` validation clips for neutral-only threshold calibration).
   - Zero emotional recordings are ever used for training, feature scaling, PCA, method selection, or threshold calibration.
   - Outputs `"Neutral-like speech"` vs `"Deviates from neutral baseline"`, a neutral anomaly score, the neutral-only decision threshold, and an explanation. It does **not** claim to classify specific emotion categories.
2. **Independent Local Speech-to-Text (`src/speech_recognition/transcriber.py`):**
   - Offline `faster-whisper` (`small` default; `base` and `tiny` options) cached under `models/whisper_cache/`.
   - Uses untrimmed 16 kHz mono audio (`ProcessedAudio.asr_signal`) to preserve sentence beginnings and endings, with anti-hallucination settings (`condition_on_previous_text=False`, `beam_size=5`) and language uncertainty warnings.
3. **Experimental Supervised Multiclass SER (Separate Comparison):**
   - Classical ML (Static-13 & 39-dim MFCC SVM/RF, plus preserved Legacy 893-dim SVM/RF), Sequential Gaussian HMM, PyTorch DNN, PyTorch Hierarchical Neural Network (HNN), and calibrated DNN-HNN / DNN-HNN-HMM hybrids.
   - Displayed separately from the neutral-only baseline and never combined into misleading hybrid percentages.

---

## 2. Folder Structure

```text
speech_emotion_complete/
├── app.py                          # 11-tab Streamlit UI (Neutral-only primary + ASR + Experimental SER)
├── pytest.ini                      # Pytest config restricting discovery to tests/
├── src_features.py                 # Legacy 893-dim DSP feature extractor (preserved)
├── dataset_utils.py                # Legacy dataset utilities (preserved)
├── train.py, train_english.py, evaluate_custom.py  # Legacy scripts (preserved)
├── config/
│   ├── settings.py                 # Centralized paths, seeds, audio/MFCC/STT config
│   └── emotion_labels.py           # Unified label mapping & missing-class reporting
├── src/
│   ├── audio/                      # loader.py (soundfile + PyAV + librosa), preprocessing.py, recording.py
│   ├── features/                   # mfcc_extractor.py (13D, 39D, legacy 893D), feature_statistics.py
│   ├── datasets/                   # manager.py, validation.py
│   ├── models/                     # neutral_baseline.py, svm_model.py, random_forest_model.py,
│   │                               # hmm_model.py, dnn_model.py, hnn_model.py, hybrid_model.py
│   ├── speech_recognition/         # transcriber.py (faster-whisper + PyAV-safe decoding)
│   ├── training/                   # validate_dataset.py, train_neutral.py, train_classical.py,
│   │                               # train_hmm.py, train_dnn.py, train_hnn.py, train_hybrid.py, run_all.py
│   ├── evaluation/                 # metrics.py, confusion_matrix.py, visualizations.py,
│   │                               # model_comparison.py, run_evaluation.py, asr_evaluation.py
│   └── inference/                  # predictor.py, pipeline.py
├── data/                           # emodb/ (535 WAVs) & custom_audio/ (15 WAVs) intact
├── models/                         # Legacy models intact; new_models/ & whisper_cache/
├── experiments/                    # Speaker-disjoint split manifests
├── reports/                        # figures/, metrics/, project_audit.md, dataset_summary.md,
│                                   # model_evaluation.md, implementation_summary.md
└── tests/                          # Unit, integration, ASR, neutral-only & Streamlit smoke tests
```

---

## 3. Environment Setup & Running the App

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open **`http://localhost:8501`** in Chrome or Edge.

### Browser Microphone Permissions & Troubleshooting
- **Localhost / HTTPS required:** Modern browsers only enable `navigator.mediaDevices.getUserMedia` on `http://localhost` or `https://` URLs (not plain LAN IP `http://10.x.x.x`).
- **Permission prompt:** Allow microphone access when prompted, or click the site-settings icon in the address bar to unblock the microphone and reload.
- **Sample rate compatibility:** `st.audio_input` uses `sample_rate=None` (browser native rate) to avoid Windows AudioContext sample-rate errors; `src/audio/preprocessing.py` resamples all recordings uniformly to `16,000 Hz`.
- **Re-recording:** Use the **Clear / Record Again** button to reset the recorder cleanly.
- **Windows Long Path (`MAX_PATH`) Note:** If `pip install torch` encounters Win32 `WinError 206` on C++ header/license paths inside deeply nested OneDrive directories, enable Windows Long Paths (`LongPathsEnabled=1`) or move the folder closer to `C:\`.

---

## 4. Datasets & Leakage Prevention

- **Berlin EmoDB (`data/emodb/`, 535 mono 16 kHz German clips):**
  - 7 classes (`Angry`, `Boredom`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`; `Surprise` is absent).
  - **Neutral-Only Baseline Splits:**
    - Neutral Train: `43` clips (`5` speakers: `03, 08, 09, 10, 11`)
    - Neutral Validation (threshold calibration): `9` clips (`1` speaker: `13`)
    - Neutral-Only LOSO CV (method selection): `52` neutral clips across the `6` train/val speakers
    - Independent Test: `27` unseen neutral + `204` unseen emotional (`4` speakers: `12, 14, 15, 16`)
  - **Supervised Multiclass Splits:** `243` train (`5` speakers) / `61` val (`1` speaker) / `231` held-out test (`4` speakers), `0` speaker overlap.
- **Custom English (`data/custom_audio/`, 15 clips, 3 classes `Angry, Happy, Sad`):** No speaker IDs and no reference transcript file; used for exploratory LOO (93.33%), cross-language shift check, and qualitative English ASR verification.

---

## 5. Verified Experimental Results

### A. Strict Neutral-Only Anomaly Detection (EmoDB Independent Test: 27 Neutral vs 204 Emotional)
*Positive class = Emotional speech (deviates from neutral); Negative class = Neutral-like.*
- **Selected Method (Neutral-Only LOSO):** `gaussian_nll`
- **Decision Threshold:** `38.8333` (`neutral_only_val_quantile_0.85` on speaker `13` neutral validation only)
- **Neutral Detection Recall (Specificity):** `96.30%` (`26/27`)
- **Emotional Anomaly Recall (TPR):** `53.43%` (`109/204`)
- **Precision / F1-Score / Balanced Accuracy:** `99.09%` / `69.43%` / `74.86%`
- **ROC-AUC / PR-AUC:** `0.8368` / `0.9755`
- **FPR / FNR:** `3.70%` / `46.57%`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[26, 1], [95, 109]]`

### B. Speech-to-Text Evaluation (`faster-whisper`)
- **German EmoDB (20 held-out test clips with verified `db.yaml` reference transcripts):**
  - `tiny` (auto-detect & manual `de`): WER = `18.23%`, CER = `6.92%`, Exact Matches = `4/20`, Lang Acc = `100.0%`
  - `small` (auto-detect & manual `de`, **default**): **WER = `5.73%`**, **CER = `2.60%`**, **Exact Matches = `12/20`**, Lang Acc = `100.0%`
- **Custom English (`data/custom_audio/`, 15 clips):** `15/15` non-empty transcriptions, `15/15` English detected (`tiny` & `small`). WER/CER is omitted because no official reference transcript file exists in `data/custom_audio/`.

### C. Experimental Supervised Multiclass SER (EmoDB Held-Out Test, `n = 231`, Separate Task)

| Model | Feature Type | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| **DNN-HNN-HMM Hybrid (α=0.50)** | 39-dim MFCC Pooled+Seq | **70.13%** | **71.50%** | **67.16%** | **67.76%** | 0.9307 |
| **SVM (39-dim MFCC)** | 39-dim MFCC (195 pooled) | 69.70% | 70.82% | 65.88% | 66.20% | 0.9309 |
| **DNN (39-dim MFCC Pooled)** | 39-dim MFCC (195 pooled) | 67.97% | 67.22% | 65.24% | 65.18% | 0.9232 |
| **DNN-HNN Hybrid (Pred Fusion)** | 39-dim MFCC Pooled+Seq | 66.23% | 67.54% | 63.38% | 63.82% | **0.9373** |
| **Random Forest (39-dim MFCC)** | 39-dim MFCC (195 pooled) | 67.10% | 67.39% | 63.48% | 63.66% | 0.9247 |
| **HNN (39-dim MFCC Hierarchical)** | 39-dim MFCC Sequence | 65.80% | 66.75% | 63.08% | 63.23% | 0.9192 |
| Legacy SVM (893-dim) | Legacy 893-dim DSP | 67.10% | 70.12% | 62.04% | 63.03% | 0.9228 |
| SVM (Static 13 MFCC) | Static 13 MFCC (65 pooled) | 66.67% | 69.09% | 62.53% | 62.55% | 0.8962 |
| Gaussian HMM (39-dim MFCC Seq) | 39-dim MFCC Sequence | 64.07% | 65.78% | 61.26% | 61.57% | 0.9000 |
| Legacy Random Forest (893-dim) | Legacy 893-dim DSP | 58.44% | 62.93% | 53.42% | 52.78% | 0.9213 |
| Random Forest (Static 13 MFCC) | Static 13 MFCC (65 pooled) | 58.01% | 61.87% | 52.65% | 51.26% | 0.9035 |

---

## 6. Training, Evaluation & Testing Commands

```powershell
# Dataset validation
python -m src.training.validate_dataset

# Train strict neutral-only baseline
python -m src.training.train_neutral

# Train experimental supervised models
python -m src.training.train_classical
python -m src.training.train_hmm
python -m src.training.train_dnn
python -m src.training.train_hnn
python -m src.training.train_hybrid

# Run unified evaluations & ASR WER/CER benchmark
python -m src.evaluation.run_evaluation
python -m src.evaluation.asr_evaluation

# Automated test suite
python -m pytest -v
```
