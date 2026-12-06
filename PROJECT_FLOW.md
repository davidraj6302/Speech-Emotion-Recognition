# Viva/project explanation

## Objective
Classify emotion-related vocal expression from speech using digital signal processing and supervised learning.

## DSP workflow
1. Acquire speech audio.
2. Convert to mono, resample to 16 kHz, trim leading/trailing silence.
3. Extract 40 MFCCs, 12 chroma features, 40 log-Mel bands, pitch/F0, RMS, zero-crossing rate, spectral centroid, bandwidth and rolloff.
4. Summarize frame-wise features using mean and standard deviation to create a fixed-length vector.

## Machine learning workflow
Use the official speaker-disjoint EmoDB train/test split. Standardize features for SVM. Train SVM and Random Forest. Compare accuracy, macro precision, macro recall and macro F1. Inspect confusion matrices. Save models for the Streamlit interface.

## Cross-language experiment
Train on German EmoDB and evaluate the unchanged classifier on labelled English/Telugu clips. Report the number of clips and speakers, class balance, accuracy and macro-F1. If there are no labels, do not claim an accuracy.

## Viva questions
- What is DSP? Mathematical processing of sampled signals to extract or modify useful information.
- What is MFCC? A compact representation of short-term speech spectral shape using mel-scale filters and cepstral coefficients.
- What is pitch? Fundamental frequency (F0) of voiced speech.
- What is RMS? Root mean square amplitude, used as a short-time energy measure.
- Why SVM? A useful supervised baseline for small-to-medium fixed feature datasets.
- Why Random Forest? A tree ensemble providing a nonlinear comparison model.
- Why speaker-independent testing? To check generalization to speakers not used during training.
- Why cross-language testing? Language, accent, speaker and recording conditions may cause domain shift.
- Does the predicted label prove the person's real emotion? No; it is a model estimate based on vocal patterns.
