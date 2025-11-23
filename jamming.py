"""
jamming.py

Implements synthetic jamming/interference types:
- Noise jamming
- Sweep (chirp) jamming
- Burst jamming
- Constant-wave (CW) jamming
"""

import numpy as np
from scipy.signal import chirp

                                        #signal to noise ratio in decibels
def add_noise_jamming(signal: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Add Gaussian noise to achieve a target SNR (in dB).
    """
    # Signal power
    sig_power = np.mean(signal**2)

    # Convert SNR from dB to linear
    snr_linear = 10 ** (snr_db / 10)

    # Noise power
    noise_power = sig_power / snr_linear

    # Generate noise
    noise = np.sqrt(noise_power) * np.random.randn(len(signal))

    return signal + noise


def add_sweep_jamming(
    signal: np.ndarray,
    fs: float,
    f_start: float = 100.0,
    f_end: float = 5000.0,
    power: float = 1.0
) -> np.ndarray:
    """
    Add a frequency-sweeping chirp jammer across the band.
    """
    n = len(signal)
    t = np.arange(n) / fs

    sweep = power * chirp(t, f_start, t[-1], f_end, method="linear")

    return signal + sweep


def add_burst_jamming(
    signal: np.ndarray,
    fs: float,
    burst_power: float = 2.0,
    burst_width: float = 0.002,     # seconds
    burst_period: float = 0.01      # seconds
) -> np.ndarray:
    """
    Add bursts of wideband noise (short, intense interference).
    """
    n = len(signal)
    t = np.arange(n) / fs

    burst = np.zeros_like(signal)

    samples_per_period = int(fs * burst_period)
    samples_on = int(fs * burst_width)

    for start in range(0, n, samples_per_period):
        end = min(start + samples_on, n)
        burst[start:end] = burst_power * np.random.randn(end - start)

    return signal + burst


def add_cw_jamming(
    signal: np.ndarray,
    fs: float,
    f_jam: float = 1200.0,   # interfering tone
    power: float = 1.5
) -> np.ndarray:
    """
    Add a strong interfering tone (constant-wave jamming).
    """
    t = np.arange(len(signal)) / fs
    jammer = power * np.sin(2 * np.pi * f_jam * t)
    return signal + jammer


# Demo visualization
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from signal_gen import generate_sine_signal

    fs = 10000
    t, clean = generate_sine_signal(fs=fs, duration=0.01, f0=1000)

    jam_noise = add_noise_jamming(clean, snr_db=5)
    jam_sweep = add_sweep_jamming(clean, fs, 100, 4000, power=1)
    jam_burst = add_burst_jamming(clean, fs, burst_power=3)
    jam_cw = add_cw_jamming(clean, fs, f_jam=1200, power=1.5)

    plt.figure(figsize=(10, 8))

    plt.subplot(4,1,1)
    plt.plot(t * 1e3, jam_noise)
    plt.title("Noise Jamming")
    plt.xlabel("Time [ms]")

    plt.subplot(4,1,2)
    plt.plot(t * 1e3, jam_sweep)
    plt.title("Sweep Jamming")

    plt.subplot(4,1,3)
    plt.plot(t * 1e3, jam_burst)
    plt.title("Burst Jamming")

    plt.subplot(4,1,4)
    plt.plot(t * 1e3, jam_cw)
    plt.title("Constant Wave (CW) Jamming")

    plt.tight_layout()
    plt.show()
