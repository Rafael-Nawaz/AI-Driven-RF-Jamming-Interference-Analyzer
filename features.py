"""
features.py

Extract numerical features from raw RF signals.
These features work well for classical ML models (RandomForest, SVM, etc.).
"""

import numpy as np
from scipy.signal import welch


def compute_fft_features(signal: np.ndarray, fs: float):
    """
    Extract FFT-based features: dominant frequency, centroid, bandwidth.
    """
    n = len(signal)

    # Compute FFT magnitude
    spectrum = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    # Avoid division by zero
    if np.sum(spectrum) == 0:
        return 0.0, 0.0, 0.0

    # Dominant frequency (peak bin)
    dom_freq = freqs[np.argmax(spectrum)]

    # Normalize for centroid/bandwidth
    spec_norm = spectrum / np.sum(spectrum)

    # Spectral centroid: Σ (freq * magnitude) / Σ magnitude
    centroid = np.sum(freqs * spec_norm)

    # Spectral bandwidth: sqrt( Σ (freq - centroid)^2 * magnitude )
    bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * spec_norm))

    return dom_freq, centroid, bandwidth


def compute_time_features(signal: np.ndarray):
    """
    Compute basic time-domain features.
    """
    rms = np.sqrt(np.mean(signal ** 2))
    peak = np.max(np.abs(signal))
    peak_to_avg = peak / (rms + 1e-8)

    # Zero-crossing rate: how often signal changes sign
    zero_crossings = np.mean(signal[:-1] * signal[1:] < 0)

    energy = np.sum(signal ** 2)

    return rms, peak_to_avg, zero_crossings, energy


def extract_features(signal: np.ndarray, fs: float):
    """
    Combine time-domain + frequency-domain features into one vector.
    Output: 1D numpy array of features.
    """

    # Time-domain features
    rms, peak_to_avg, zero_crossings, energy = compute_time_features(signal)

    # Spectrum features
    dom_freq, centroid, bandwidth = compute_fft_features(signal, fs)

    return np.array([
        rms,
        peak_to_avg,
        zero_crossings,
        energy,
        dom_freq,
        centroid,
        bandwidth,
    ], dtype=np.float32)


def batch_extract_features(X: np.ndarray, fs: float):
    """
    Extract features for all signals in X.
    X: shape (n_samples, n_points)
    Returns: (n_samples, n_features)
    """
    features = [extract_features(x, fs) for x in X]
    return np.vstack(features)


"""
how this should look like:

Before vs After:

Before (Raw Data):

Signal 1: [0.5, 0.3, 0.8, 0.1, ... ] (100 numbers)
Signal 2: [0.2, 0.9, 0.4, 0.7, ... ] (100 numbers)

After (Features):
Signal 1: [rms=0.6, peak_avg=2.1, zero_cross=0.4, energy=3.2, dom_freq=1000, centroid=1050, bw=200]
Signal 2: [rms=1.2, peak_avg=3.8, zero_cross=0.7, energy=8.1, dom_freq=1200, centroid=1800, bw=500]


"""