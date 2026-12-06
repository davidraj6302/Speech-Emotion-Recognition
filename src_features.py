
import numpy as np
import librosa

TARGET_SR = 16000


def _stats(x):
    """Calculate robust statistical summaries."""
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]

    if not x.size:
        return [0.0] * 5

    return [
        float(np.mean(x)),
        float(np.std(x)),
        float(np.median(x)),
        float(np.percentile(x, 10)),
        float(np.percentile(x, 90)),
    ]


def extract_features(audio_path=None, audio_array=None, sample_rate=None):

    if audio_array is None:
        y, sr = librosa.load(
            str(audio_path),
            sr=TARGET_SR,
            mono=True
        )
    else:
        y = np.asarray(audio_array, dtype=np.float32).squeeze()
        sr = int(sample_rate or TARGET_SR)

        if y.ndim != 1:
            raise ValueError("Audio must be mono.")

        if sr != TARGET_SR:
            y = librosa.resample(
                y,
                orig_sr=sr,
                target_sr=TARGET_SR
            )
            sr = TARGET_SR

    y = np.nan_to_num(y.astype(np.float32))

    if not y.size:
        raise ValueError("Audio is empty.")

    y, _ = librosa.effects.trim(y, top_db=30)

    if len(y) < int(0.25 * sr):
        raise ValueError("Audio is too short.")

    peak = np.max(np.abs(y))

    if peak > 0:
        y = y / peak

    n_fft = 1024
    hop = 256

    out = []

    # 1. MFCC features and their temporal changes
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=40,
        n_fft=n_fft, hop_length=hop
    )

    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    for matrix in (mfcc, mfcc_delta, mfcc_delta2):
        for row in matrix:
            out.extend(_stats(row))

    # 2. Chroma features
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr,
        n_fft=n_fft, hop_length=hop
    )

    for row in chroma:
        out.extend(_stats(row))

    # 3. Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=n_fft,
        hop_length=hop,
        n_mels=40
    )

    mel_db = librosa.power_to_db(mel + 1e-10)

    for row in mel_db:
        out.extend(_stats(row))

    # 4. Spectral and energy features
    descriptors = [
        librosa.feature.spectral_centroid(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop
        )[0],

        librosa.feature.spectral_bandwidth(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop
        )[0],

        librosa.feature.spectral_rolloff(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop
        )[0],

        librosa.feature.zero_crossing_rate(
            y, frame_length=n_fft, hop_length=hop
        )[0],

        librosa.feature.rms(
            y=y, frame_length=n_fft, hop_length=hop
        )[0],
    ]

    for descriptor in descriptors:
        out.extend(_stats(descriptor))

    # 5. Fundamental frequency / pitch
    f0 = librosa.yin(
        y,
        fmin=65,
        fmax=400,
        sr=sr,
        frame_length=n_fft,
        hop_length=hop
    )

    voiced = f0[np.isfinite(f0) & (f0 > 0)]

    out.extend(_stats(voiced))

    # 6. Pitch variability
    if voiced.size:
        out.extend([
            float(np.percentile(voiced, 25)),
            float(np.percentile(voiced, 75)),
            float(np.max(voiced) - np.min(voiced))
        ])
    else:
        out.extend([0.0, 0.0, 0.0])

    return np.asarray(out, dtype=np.float32)
