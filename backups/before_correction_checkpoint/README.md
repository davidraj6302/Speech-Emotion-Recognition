# Speech Recognition & Speech Emotion Classification System

A complete, research-oriented **Speech Emotion Recognition (SER)** and **Local Speech-to-Text (ASR)** system built by upgrading the existing Berlin EmoDB & Custom English SER project while preserving all original datasets, baseline models, legacy 893-dimensional feature extraction, and interactive Streamlit workflows.

---

## 1. Project Overview & System Architecture

This system separates **what is spoken** (Speech-to-Text via offline `faster-whisper`) from **how it is spoken** (Speech Emotion Classification via classical ML, Gaussian HMM, PyTorch DNN, PyTorch Hierarchical Neural Network, and calibrated DNN-HNN / DNN-HNN-HMM hybrids), alongside a dedicated **Neutral-Only Speech Baseline** for out-of-distribution emotional deviation analysis.

```text
Audio Input (WAV/FLAC/MP3/OGG or Microphone)
   │
   ▼
Common Preprocessing Pipeline (src/audio/preprocessing.py)
   ├── Mono conversion, 16 kHz resampling, silence trimming (top_db=30), peak normalization
   ├── Validation (empty, corrupt, silent, <0.25s, NaN/Inf, max duration)
   └── Preserves raw audio for playback
   │
   ├──► Feature Extractors (src/features/mfcc_extractor.py)
   │      ├── Static 13-dim MFCC (frame matrix & 65-dim pooled stats)
   │      ├── 39-dim MFCC + Δ + ΔΔ (frame matrix & 195-dim pooled stats)
   │      └── Legacy 893-dim DSP vector (src_features.py, preserved)
   │
   ├──► Emotion Classifiers (src/inference/predictor.py)
   │      ├── Classical ML: SVM & Random Forest (Static-13 & 39-dim MFCC)
   │      ├── Sequential: Class-Conditional Gaussian HMM (39-dim sequences)
   │      ├── Deep Learning: PyTorch DNN (pooled), HNN (masked Conv1D + attention), Hybrid
   │      ├── Neutral Baseline: PCA + Ledoit-Wolf Mahalanobis + One-Class SVM
   │      └── Legacy Baselines: German EmoDB 893-dim SVM/RF & English 3-class SVM
   │
   └──► Independent Speech-to-Text (src/speech_recognition/transcriber.py)
          └── Local offline faster-whisper (cached in models/whisper_cache/)
```

---

## 2. Technologies

- **Signal Processing & Audio:** `librosa`, `soundfile`, `scipy`, `numpy`
- **Classical ML & Sequential Models:** `scikit-learn`, `hmmlearn`, `joblib`, `pandas`
- **Deep Learning:** `torch` (PyTorch)
- **Speech Recognition:** `faster-whisper` (local CTranslate2 Whisper inference, no external API keys)
- **Visualization & UI:** `matplotlib`, `seaborn`, `streamlit`
- **Dataset & Testing:** `audformat`, `pytest`

---

## 3. Folder Structure

```text
speech_emotion_complete/
├── app.py                          # 11-tab Streamlit application (upgraded in-place)
├── src_features.py                 # Legacy 893-dim feature extractor (preserved)
├── dataset_utils.py                # Legacy dataset helpers (preserved)
├── train.py                        # Legacy EmoDB training script (preserved)
├── train_english.py                # Legacy English 3-class experiment (preserved)
├── evaluate_custom.py              # Cross-language evaluation script (preserved)
├── config/
│   ├── settings.py                 # Paths, seeds, audio/MFCC/STT configuration
│   └── emotion_labels.py           # Unified label mapping & coverage checks
├── src/
│   ├── audio/                      # loader.py, preprocessing.py, recording.py
│   ├── features/                   # mfcc_extractor.py, feature_statistics.py
│   ├── datasets/                   # manager.py, validation.py
│   ├── models/                     # svm_model.py, random_forest_model.py, hmm_model.py,
│   │                               # dnn_model.py, hnn_model.py, hybrid_model.py, neutral_baseline.py
│   ├── speech_recognition/         # transcriber.py
│   ├── training/                   # validate_dataset.py, train_classical.py, train_neutral.py,
│   │                               # train_hmm.py, train_dnn.py, train_hnn.py, train_hybrid.py, run_all.py
│   ├── evaluation/                 # metrics.py, confusion_matrix.py, visualizations.py,
│   │                               # model_comparison.py, run_evaluation.py
│   └── inference/                  # predictor.py, pipeline.py
├── data/
│   ├── emodb/                      # Berlin EmoDB (535 WAVs, intact)
│   └── custom_audio/               # Custom English clips (15 WAVs, intact)
├── models/
│   ├── *.joblib, metadata.json     # Legacy baseline artifacts (intact)
│   ├── new_models/                 # Newly trained models, scalers, encoders, metadata
│   └── whisper_cache/              # Cached offline Whisper weights
├── experiments/                    # Speaker-disjoint split manifests & summaries
├── reports/
│   ├── figures/                    # High-res PNGs (loss/acc curves, CMs, ROC/PR, comparisons)
│   ├── metrics/                    # CSV & JSON experiment outputs
│   ├── project_audit.md
│   ├── dataset_summary.md
│   ├── model_evaluation.md
│   └── implementation_summary.md
├── tests/                          # Automated unit, integration & Streamlit smoke tests
└── requirements.txt
```

---

## 4. Dataset Setup & Leakage Prevention

1. **Berlin EmoDB (`data/emodb/`):** 535 mono 16 kHz German utterances across 10 actors and 7 classes (`Angry`, `Boredom`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`). EmoDB does **not** include `Surprise` (it includes `Boredom` instead; no missing class is fabricated).
   - **Train split:** 243 utterances (`5` speakers: `03, 08, 09, 10, 11`)
   - **Validation split:** 61 utterances (`1` speaker: `13` — chosen because speaker `13` contains >= 5 samples in all 7 classes)
   - **Held-out Test split:** 231 utterances (`4` speakers: `12, 14, 15, 16`)
   - **Speaker overlap:** `0` across all splits. All scalers, class weights, early stopping, hyperparameter tuning, and temperature calibration use training/validation splits only.
2. **Custom English (`data/custom_audio/`):** 15 recordings (`Angry`: 5, `Happy`: 5, `Sad`: 5). Used solely for the legacy English LOO experiment (93.33% LOO) and cross-language shift check.
3. **Optional Extra Neutral Speech (`data/neutral_speech/`):** Place additional neutral `.wav` files (or a `labels.csv`) here to extend the neutral-only baseline automatically.

---

## 5. Environment Setup & Dependency Installation

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Windows Path Length Note:** If the project folder is nested deeply inside OneDrive/Desktop and `pip install torch` fails with `Windows Long Path` (`Errno 2` / `WinError 206`) on C++ header files, enable Windows Long Paths (`LongPathsEnabled = 1`) or move the project closer to `C:\`.

---

## 6. Model & Feature Methodology

- **MFCC Features:**
  - **13-Dim Static MFCC:** 13 cepstral coefficients per frame (`n_fft=512`, `hop_length=160`, `40` Mel bands, `16 kHz`), pooled via `[mean, std, median, p10, p90]` into 65 utterance features.
  - **39-Dim MFCC:** 13 static + 13 first-order Delta (Δ) + 13 second-order Delta-Delta (ΔΔ) concatenated in order `[mfcc, delta, delta2]` (39 per frame, 195 pooled). Short utterances use adaptive delta widths/edge padding.
  - **Legacy 893-Dim DSP:** Preserved intact in `src_features.py`.
- **Gaussian HMM (`src/models/hmm_model.py`):** One diagonal-covariance `GaussianHMM` per emotion class fit on training sequences; hidden state count (`n_states=2..8`) and temperature calibration tuned on validation data only.
- **DNN (`src/models/dnn_model.py`):** PyTorch MLP (`195 -> 128 -> 64 -> 7`) with BatchNorm, ReLU, Dropout, training-only class weights, AdamW, `ReduceLROnPlateau`, and early stopping.
- **Hierarchical Neural Network (`src/models/hnn_model.py`):**
  - **Level 1 (Frame-Level):** Masked 1D temporal convolutions over 39-dim frame sequences (padding zeroed prior to convolutions).
  - **Level 2 (Utterance-Level):** Masked additive attention pooling + masked temporal mean pooling to an utterance embedding, followed by a linear classification head.
- **DNN-HNN Hybrid & HMM Integration (`src/models/hybrid_model.py`):** Evaluates both end-to-end feature-level fusion and validation-weighted prediction-level fusion, plus calibrated convex integration with Gaussian HMM (`DNN-HNN-HMM Hybrid`), selecting strategies strictly on validation macro-F1.
- **Neutral-Only Baseline (`src/models/neutral_baseline.py`):** Unsupervised/one-class reference model (`StandardScaler` + `PCA` + Ledoit-Wolf Mahalanobis distance + `OneClassSVM`) trained strictly on neutral speech (`43` utterances) to detect emotional speech as out-of-distribution deviation. It is **not** a 7-class classifier.

---

## 7. Training, Evaluation & Execution Commands

### Individual Commands
```powershell
python -m src.training.validate_dataset
python -m src.training.train_classical
python -m src.training.train_neutral
python -m src.training.train_hmm
python -m src.training.train_dnn
python -m src.training.train_hnn
python -m src.training.train_hybrid
python -m src.evaluation.run_evaluation
```

### Master Pipeline Command
```powershell
python -m src.training.run_all
python -m src.training.run_all --skip-existing
```

### Launch Streamlit Application
```powershell
streamlit run app.py
```

### Run Automated Tests
```powershell
python -m pytest -v
```

---

## 8. Verified Evaluation Results (Berlin EmoDB Held-Out Test, `n=231`, 4 Unseen Speakers)

| Model | Feature Type | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC (Macro) |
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

### Separate Experiments (Not Directly Comparable)
- **Neutral-Only Baseline (EmoDB Test: 27 Neutral vs 204 Emotional):** ROC-AUC = `0.8611` (`0.8706` One-Class SVM), PR-AUC = `0.9789`, Emotional TPR = `54.90%`, Neutral Acceptance (TNR) = `88.89%`.
- **Custom English Experimental SVM (15 clips, 3 classes):** `93.33%` Leave-One-Out accuracy (exploratory only). Unchanged German Legacy SVM scored `0.00%` cross-language accuracy on these 15 clips.

### Graph & Metric Locations
- Metrics CSV / JSON: `reports/metrics/model_comparison.csv`, `reports/metrics/model_comparison.json`, `reports/metrics/neutral_baseline_metrics.json`
- Figures: `reports/figures/` (confusion matrices, ROC/PR curves, DNN/HNN/Hybrid epoch curves, classical CV charts, HMM state validation & transition matrices, neutral baseline analysis, MFCC visualization, dataset distribution)
- Reports: `reports/project_audit.md`, `reports/dataset_summary.md`, `reports/model_evaluation.md`, `reports/implementation_summary.md`

---

## 9. Speech-to-Text Setup & Troubleshooting

- **Local Offline Whisper:** `faster-whisper` caches downloaded models under `models/whisper_cache/` (the `tiny` model is pre-cached). If running in a fresh offline environment without cached weights, emotion classification continues working normally while the UI displays setup instructions.
- **No Microphone / Browser Permissions:** Use the `Upload audio file` option (`WAV`, `FLAC`, `MP3`, `OGG`).
- **Silent or Short Audio Errors:** The preprocessing pipeline requires at least `0.25 s` of active speech after silence trimming (`top_db=30`).
