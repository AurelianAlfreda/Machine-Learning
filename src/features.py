
import numpy as np
import librosa


def extract_features(file_path):

    # Load audio
    audio, sr = librosa.load(
        file_path,
        sr=22050,
        mono=True
    )

    # Trim silence
    audio, _ = librosa.effects.trim(
        audio,
        top_db=25
    )

    # MFCC: 20 coefficient
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=20,
        n_fft=2048,
        hop_length=512
    )

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # Chroma: 12 features
    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=sr,
        n_fft=2048,
        hop_length=512
    )

    chroma_mean = np.mean(
        chroma,
        axis=1
    )

    # Spectral contrast: 7 features
    contrast = librosa.feature.spectral_contrast(
        y=audio,
        sr=sr,
        n_fft=2048,
        hop_length=512
    )

    contrast_mean = np.mean(
        contrast,
        axis=1
    )

    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(
        audio
    )

    zcr_mean = np.mean(zcr)
    zcr_std = np.std(zcr)

    # RMS Energy
    rms = librosa.feature.rms(
        y=audio,
        frame_length=2048,
        hop_length=512
    )

    rms_mean = np.mean(rms)
    rms_std = np.std(rms)

    # Combine features
    features = np.concatenate([
        mfcc_mean,
        mfcc_std,
        chroma_mean,
        contrast_mean,
        [zcr_mean, zcr_std],
        [rms_mean, rms_std]
    ])

    return features
