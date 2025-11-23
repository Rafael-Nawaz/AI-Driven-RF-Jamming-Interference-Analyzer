"""
signal_gen.py

Basic RF-style signal generators:
- Sine wave
- Simple BPSK-like modulated signal
- Pulsed (burst) sine wave

All functions return (t, x):
- t: time axis (NumPy array)
- x: signal samples (NumPy array)
"""

import numpy as np

                    #fs is the sampling rate 
def generate_time_axis(fs: float, duration: float) -> np.ndarray:
    """
    Create a time axis from 0 to duration with sampling rate fs.
    """
    n_samples = int(fs * duration)
    t = np.arange(n_samples) / fs
    return t


def generate_sine_signal(
    fs: float = 10_000, #10000 samples per second
    duration: float = 0.01, #duration of the signal in seconds
    f0: float = 1_000.0, # 1khz frequency of the sine wave in Hz
    amplitude: float = 1.0, #amplitude of the sine wave
    phase: float = 0.0, #phase of the sine wave in radians
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a simple sine wave: x(t) = A * sin(2*pi*f0*t + phase)
    """
    t = generate_time_axis(fs, duration)
    x = amplitude * np.sin(2 * np.pi * f0 * t + phase)
    return t, x


def generate_bpsk_signal(
    fs: float = 10_000,
    duration: float = 0.02,
    carrier_freq: float = 1_000.0,
    symbol_rate: float = 500.0,
    amplitude: float = 1.0,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a simple BPSK-like modulated signal.

    Steps (simplified):
    - Create random bits {0,1}
    - Map to symbols {-1, +1}
    - Upsample symbols to match sampling rate (piecewise constant baseband)
    - Multiply by a sine carrier (BPSK modulation)
    """
    rng = np.random.default_rng(random_state)

    t = generate_time_axis(fs, duration)
    n_samples = len(t)

    samples_per_symbol = int(fs / symbol_rate)
    n_symbols = int(np.ceil(n_samples / samples_per_symbol))

    # Random bits -> symbols in {-1, +1}
    bits = rng.integers(0, 2, size=n_symbols)
    symbols = 2 * bits - 1  # 0 -> -1, 1 -> +1

    # Upsample: repeat each symbol for samples_per_symbol samples
    baseband = np.repeat(symbols, samples_per_symbol)
    baseband = baseband[:n_samples]  # trim to exact length

    # Carrier
    carrier = np.sin(2 * np.pi * carrier_freq * t)

    # BPSK modulation
    x = amplitude * baseband * carrier
    return t, x


def generate_pulsed_sine_signal(
    fs: float = 10_000,
    duration: float = 0.02,
    carrier_freq: float = 1_000.0,
    amplitude: float = 1.0,
    pulse_width: float = 0.002,   # seconds the pulse is "on"
    pulse_period: float = 0.005,  # seconds between pulse starts
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a pulsed sine signal (like a simple radar or burst transmission).

    - Start with a sine carrier.
    - Multiply by a square pulse train (0 or 1).
    """
    t = generate_time_axis(fs, duration)
    n_samples = len(t)

    # Base sine
    carrier = np.sin(2 * np.pi * carrier_freq * t)

    # Pulse train (0/1)
    pulse = np.zeros_like(t)
    samples_per_period = int(fs * pulse_period)
    samples_on = int(fs * pulse_width)

    # For each period, turn the pulse "on" for samples_on samples
    for start in range(0, n_samples, samples_per_period):
        end = min(start + samples_on, n_samples)
        pulse[start:end] = 1.0

    x = amplitude * carrier * pulse
    return t, x


# Small demo for quick testing
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    fs = 10_000

    # 1) Sine
    t_sine, x_sine = generate_sine_signal(fs=fs, duration=0.01, f0=1_000)

    # 2) BPSK
    t_bpsk, x_bpsk = generate_bpsk_signal(fs=fs, duration=0.02,
                                          carrier_freq=1_000,
                                          symbol_rate=500)

    # 3) Pulsed sine
    t_pulse, x_pulse = generate_pulsed_sine_signal(fs=fs, duration=0.02,
                                                   carrier_freq=1_000,
                                                   pulse_width=0.002,
                                                   pulse_period=0.005)

    plt.figure(figsize=(10, 6))

    plt.subplot(3, 1, 1)
    plt.plot(t_sine * 1e3, x_sine)
    plt.title("Sine Wave")
    plt.xlabel("Time [ms]")
    plt.ylabel("Amplitude")

    plt.subplot(3, 1, 2)
    plt.plot(t_bpsk * 1e3, x_bpsk)
    plt.title("BPSK-like Modulated Signal")
    plt.xlabel("Time [ms]")
    plt.ylabel("Amplitude")

    plt.subplot(3, 1, 3)
    plt.plot(t_pulse * 1e3, x_pulse)
    plt.title("Pulsed Sine Signal")
    plt.xlabel("Time [ms]")
    plt.ylabel("Amplitude")

    plt.tight_layout()
    plt.show()
