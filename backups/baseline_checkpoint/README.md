# Speech Emotion Recognition Using Speech Signal Processing

Complete educational project: Librosa DSP features, SVM and Random Forest comparison, Streamlit interface, and a cross-language evaluation experiment.

## Dataset
Use the exact dataset provided by the lecturer: https://zenodo.org/records/7447302 . It is Berlin EmoDB: German acted speech, 10 actors, 535 selected utterances, 16 kHz WAV, six speakers in train and four in test. Metadata uses audformat. Labels: anger, boredom, disgust, fear, happiness, neutral, sadness. Follow the supplied record unless your lecturer approves a newer release.

## Windows setup
Install Python 3.11 and VS Code. In terminal:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` then activate again.

## Dataset placement
Download `emodb.zip` from the Zenodo page and extract into `data/emodb/`. The folder should directly contain the audformat database metadata and `wav/` audio folder. Avoid an accidental nested `data/emodb/emodb/` directory; if present, point the scripts to the inner folder or move its contents up.

## Train and compare

```powershell
python train.py
```

This reads the official train/test tables, extracts MFCC/chroma/Mel/pitch/energy/spectral features, trains SVM and Random Forest, and creates metrics and confusion matrices in `reports/`. Trained models are saved in `models/`.

Both model results are reported. The demo chooses the higher macro-F1 model based on the test metrics; for a rigorous research study, choose the model on a speaker-disjoint validation set and reserve the official test set for final evaluation. Disclose this in the report.

## Run app

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal, normally http://localhost:8501. Upload WAV/FLAC/MP3/OGG to view prediction, class scores, waveform and spectrogram.

## English/Telugu comparison experiment
Record your own clips with informed consent, using a quiet room and one speaker at a time. Try multiple speakers and examples per emotion. Use the same seven categories. Keep your evaluation speakers separate from any data used for training or adaptation. Put recordings and a CSV in `data/custom_audio/`:

```csv
filepath,emotion
speaker01_happy.wav,happiness
speaker01_neutral.wav,neutral
speaker02_sad.wav,sadness
```

Then run:

```powershell
python evaluate_custom.py
```

This evaluates the unchanged EmoDB-trained model and writes `reports/custom_language_evaluation.csv`. A handful of clips is only a pilot. If recordings are unlabelled, the app can produce predictions but accuracy cannot be calculated. Language, accent, acted vs spontaneous speech, speaker and microphone differences can affect performance.

## Viva topics
- DSP: processing sampled signals to extract useful information.
- MFCC: compact cepstral representation of short-term spectral envelope on a mel scale.
- Pitch/F0: fundamental frequency of voiced speech.
- RMS: frame-level signal energy/amplitude measure.
- SVM: supervised classifier, useful baseline for fixed-length feature vectors.
- Random Forest: ensemble of decision trees for nonlinear classification.
- Speaker-independent split: evaluates on speakers unseen during training.
- Confusion matrix: shows which classes the model mixes up.
- Emotion prediction is an estimate of vocal expression, not a diagnosis or certainty about internal feelings.
