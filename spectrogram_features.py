"""
spectrogram_features.py

Generate spectrograms from RF signals to feed into a CNN.
"""

import numpy as np
from scipy.signal import spectrogram


def compute_spectrogram(
    signal: np.ndarray,
    fs: float,
    nperseg: int = 32,
    noverlap: int = 16,
) -> np.ndarray:
    """
    Compute a log-magnitude spectrogram for a 1D signal.

    Returns: 2D array (freq_bins, time_bins), normalized to [0, 1].
    """
    f, t, Sxx = spectrogram(
        signal,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="spectrum",
        mode="magnitude",
    )

    # Avoid log(0)
    Sxx = Sxx + 1e-10

    # Convert to dB scale (optional but common)
    Sxx_db = 20 * np.log10(Sxx)

    # Normalize per-sample to [0, 1]
    Sxx_db -= Sxx_db.min()
    Sxx_db /= (Sxx_db.max() + 1e-8)

    return Sxx_db.astype(np.float32)


def batch_compute_spectrograms(
    X: np.ndarray,
    fs: float,
    nperseg: int = 32,
    noverlap: int = 16,
) -> np.ndarray:
    """
    Compute spectrograms for all signals in X.

    X: (n_samples, n_points)
    Returns: (n_samples, 1, freq_bins, time_bins)
             (1 channel added for CNN)
    """
    specs = [
        compute_spectrogram(x, fs, nperseg=nperseg, noverlap=noverlap)
        for x in X
    ]

    specs = np.stack(specs, axis=0)   # (N, F, T)
    specs = specs[:, None, :, :]      # (N, 1, F, T)
    return specs
