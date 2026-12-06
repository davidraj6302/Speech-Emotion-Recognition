# Model Evaluation Report — Berlin EmoDB & Auxiliary Experiments

## 1. Supervised Model Comparison (Berlin EmoDB Speaker-Disjoint Held-Out Test)
- **Dataset:** Berlin EmoDB (`deu`, 7 classes: `Angry, Boredom, Disgust, Fear, Happy, Neutral, Sad`)
- **Missing from 7-target emotions:** `Surprise` (EmoDB contains `Boredom` instead; no class was fabricated).
- **Held-out Test Set:** `231` utterances across `4` unseen speakers (`12, 14, 15, 16`).
- **Speaker Overlap:** `0` speakers between train/val and test.

| Model | Feature Type | Split Protocol | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| DNN-HNN-HMM Hybrid (a=0.50) | 39-dim MFCC Pooled+Seq | 243 train / 61 val (speaker-disjoint) | 70.13% | 71.50% | 67.16% | **67.76%** | 68.68% | 0.9307 | 0.7659 |
| SVM (39-dim MFCC) | 39-dim MFCC+D+DD (195 pooled) | 304 (6 speakers, 5-fold GroupKFold) | 69.70% | 70.82% | 65.88% | **66.20%** | 67.35% | 0.9309 | 0.7690 |
| DNN (39-dim MFCC Pooled) | 39-dim MFCC+D+DD (195 pooled) | 243 train / 61 val (speaker-disjoint) | 67.97% | 67.22% | 65.24% | **65.18%** | 66.54% | 0.9232 | 0.7490 |
| DNN-HNN Hybrid (prediction_level_fusion) | 39-dim MFCC Pooled+Seq | 243 train / 61 val (speaker-disjoint) | 66.23% | 67.54% | 63.38% | **63.82%** | 64.87% | 0.9373 | 0.7540 |
| Random Forest (39-dim MFCC) | 39-dim MFCC+D+DD (195 pooled) | 304 (6 speakers, 5-fold GroupKFold) | 67.10% | 67.39% | 63.48% | **63.66%** | 64.88% | 0.9247 | 0.7201 |
| HNN (39-dim MFCC Hierarchical) | 39-dim MFCC Sequence | 243 train / 61 val (speaker-disjoint) | 65.80% | 66.75% | 63.08% | **63.23%** | 64.03% | 0.9192 | 0.7217 |
| Legacy SVM (893-dim) | Legacy 893-dim DSP | 304 (6 speakers) | 67.10% | 70.12% | 62.04% | **63.03%** | 64.82% | 0.9228 | 0.7467 |
| SVM (Static 13 MFCC) | Static 13 MFCC (65 pooled) | 304 (6 speakers, 5-fold GroupKFold) | 66.67% | 69.09% | 62.53% | **62.55%** | 64.37% | 0.8962 | 0.6692 |
| Gaussian HMM (39-dim MFCC Seq) | 39-dim MFCC Sequence | 243 train / 61 val (speaker-disjoint) | 64.07% | 65.78% | 61.26% | **61.57%** | 62.66% | 0.9000 | 0.6909 |
| Legacy Random Forest (893-dim) | Legacy 893-dim DSP | 304 (6 speakers) | 58.44% | 62.93% | 53.42% | **52.78%** | 54.88% | 0.9213 | 0.7014 |
| Random Forest (Static 13 MFCC) | Static 13 MFCC (65 pooled) | 304 (6 speakers, 5-fold GroupKFold) | 58.01% | 61.87% | 52.65% | **51.26%** | 53.97% | 0.9035 | 0.6477 |

## 2. Neutral-Only Speech Baseline (Strict Neutral-Only Training & Independent Test)
- **Scope:** Trained strictly on `43` neutral training utterances (`5` German speakers), method-selected via Neutral-Only LOSO (`52` neutral), threshold-calibrated strictly on `9` neutral validation utterances (`speaker 13`), evaluated independently on `231` unseen test utterances (`27` neutral, `204` emotional).
- **Note:** Zero emotional recordings entered training, scaling, PCA, method selection, or threshold calibration. This is NOT a 7-class supervised emotion classifier.
- **Selected One-Class Method:** `gaussian_nll` (Threshold `38.8333` via `neutral_only_val_quantile_0.85`)
- **Neutral Detection Recall (Specificity / TNR):** 96.30%
- **Emotional Anomaly Recall (Sensitivity / TPR):** 53.43%
- **Precision / F1-Score / Balanced Accuracy:** 99.09% / 69.43% / 74.86%
- **FPR / FNR:** 3.70% / 46.57%
- **ROC-AUC / PR-AUC:** 0.8368 / 0.9755
- **Confusion Matrix (rows=true [Neutral, Emotional], cols=pred):** `[[26, 1], [95, 109]]`

## 3. Cross-Language Experiment (Custom English Dataset, Incompatible Protocol)
- **Dataset:** `data/custom_audio/labels.csv` (`15` recordings, 3 classes: `Angry, Happy, Sad`).
- **Unchanged German Legacy SVM Cross-Language Accuracy:** 0.00% (demonstrates domain shift across language, speaker, and microphone conditions).
- **English Experimental SVM (3-class LOO):** 93.33% Leave-One-Out on 15 clips (exploratory only; not comparable to speaker-disjoint EmoDB test accuracy).

## 4. Generated Artifacts
- Metrics CSV: `reports/metrics/model_comparison.csv`
- Metrics JSON: `reports/metrics/model_comparison.json`
- Neutral Baseline Metrics: `reports/metrics/neutral_baseline_metrics.json`
- Figures Directory: `reports/figures/`