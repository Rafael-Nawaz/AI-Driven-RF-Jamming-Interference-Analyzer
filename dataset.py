"""
dataset.py will:
Randomly pick a signal type: sine, bpsk, pulsed

Randomly pick a jamming scenario:
-normal → no jamming (clean)
-degraded → mild jamming
-jammed → heavy jamming

Randomly pick a jamming type: noise, sweep, burst, cw (or none for normal)
Apply the jammer
Save everything into NumPy arrays:

X → signals, shape (n_samples, n_points)

y_state → 0 = Normal, 1 = Degraded, 2 = Jammed

y_signal_type → which kind of base signal

y_jamming_type → which jammer was used
"""

import numpy as np

from signal_gen import (
    generate_sine_signal,
    generate_bpsk_signal,
    generate_pulsed_sine_signal,
)
from jamming import (
    add_noise_jamming,
    add_sweep_jamming,
    add_burst_jamming,
    add_cw_jamming,
)

# Label mapping for the "state" of the signal
STATE_TO_INT = {
    "normal": 0,
    "degraded": 1,
    "jammed": 2,
}

SIGNAL_TYPES = ["sine", "bpsk", "pulsed"]
JAMMING_TYPES = ["none", "noise", "sweep", "burst", "cw"]


def generate_clean_signal(signal_type: str, fs: float, duration: float, rng) -> np.ndarray:
    """
    Create a clean baseband RF-like signal.
    """
    if signal_type == "sine":
        f0 = rng.uniform(800, 1500)  # random carrier frequency
        _, x = generate_sine_signal(fs=fs, duration=duration, f0=f0)
    elif signal_type == "bpsk":
        carrier = rng.uniform(800, 1500)
        symbol_rate = rng.uniform(300, 800)
        _, x = generate_bpsk_signal(
            fs=fs, duration=duration,
            carrier_freq=carrier, symbol_rate=symbol_rate
        )
    elif signal_type == "pulsed":
        carrier = rng.uniform(800, 1500)
        pulse_width = rng.uniform(0.001, 0.004)
        pulse_period = rng.uniform(0.004, 0.007)
        _, x = generate_pulsed_sine_signal(
            fs=fs, duration=duration,
            carrier_freq=carrier,
            pulse_width=pulse_width,
            pulse_period=pulse_period,
        )
    else:
        raise ValueError(f"Unknown signal_type: {signal_type}")

    return x.astype(np.float32)


def apply_jamming_by_state(
    clean: np.ndarray,
    fs: float,
    state: str,
    jamming_type: str,
    rng,
) -> np.ndarray:
    """
    Given a clean signal and a target state (normal/degraded/jammed),
    apply a jamming type with different strengths.
    """
    if state == "normal" or jamming_type == "none":
        return clean.copy()

    # Different parameter ranges for degraded vs jammed
    if state == "degraded":
        # milder interference
        snr_range = (10, 20)  # for noise jamming
        power_range = (0.5, 1.5)
    elif state == "jammed":
        snr_range = (0, 5)
        power_range = (1.5, 4.0)
    else:
        raise ValueError(f"Unknown state: {state}")

    if jamming_type == "noise":
        snr_db = rng.uniform(*snr_range)
        jammed = add_noise_jamming(clean, snr_db=snr_db)

    elif jamming_type == "sweep":
        f_start = rng.uniform(100, 500)
        f_end = rng.uniform(2000, 4500)
        power = rng.uniform(*power_range)
        jammed = add_sweep_jamming(clean, fs, f_start=f_start, f_end=f_end, power=power)

    elif jamming_type == "burst":
        burst_power = rng.uniform(*power_range)
        burst_width = rng.uniform(0.001, 0.004)
        burst_period = rng.uniform(0.004, 0.01)
        jammed = add_burst_jamming(
            clean, fs,
            burst_power=burst_power,
            burst_width=burst_width,
            burst_period=burst_period,
        )

    elif jamming_type == "cw":
        f_jam = rng.uniform(800, 1500)  # near typical carrier
        power = rng.uniform(*power_range)
        jammed = add_cw_jamming(clean, fs, f_jam=f_jam, power=power)

    else:
        raise ValueError(f"Unknown jamming_type: {jamming_type}")

    return jammed.astype(np.float32)


def generate_sample(fs: float, duration: float, rng) -> dict:
    """
    Generate one (signal, labels) sample.
    """
    # Choose signal type
    signal_type = rng.choice(SIGNAL_TYPES)

    # Choose state
    state = rng.choice(["normal", "degraded", "jammed"],
                       p=[0.4, 0.3, 0.3])

    # Choose jamming type (no jamming if state is normal)
    if state == "normal":
        jamming_type = "none"
    else:
        jamming_type = rng.choice(["noise", "sweep", "burst", "cw"])

    clean = generate_clean_signal(signal_type, fs, duration, rng)
    jammed = apply_jamming_by_state(clean, fs, state, jamming_type, rng)

    return {
        "signal": jammed,              # what ML will see
        "clean_signal": clean,         # optional (could be useful later)
        "state": state,
        "signal_type": signal_type,
        "jamming_type": jamming_type,
    }


def build_dataset(
    n_samples: int = 2000,
    fs: float = 10_000,
    duration: float = 0.01,
    seed: int = 42,
    out_path: str = "data_rf_dataset.npz",
) -> None:
    """
    Generate many samples and save them to a .npz file.
    """
    rng = np.random.default_rng(seed)

    # Pre-allocate arrays
    n_points = int(fs * duration)
    X = np.zeros((n_samples, n_points), dtype=np.float32)
    y_state = np.zeros(n_samples, dtype=np.int64)
    y_signal_type = np.zeros(n_samples, dtype=np.int64)
    y_jamming_type = np.zeros(n_samples, dtype=np.int64)

    # Make string->int mappings for signal/jamming types
    signal_type_to_int = {name: i for i, name in enumerate(SIGNAL_TYPES)}
    jamming_type_to_int = {name: i for i, name in enumerate(JAMMING_TYPES)}

    for i in range(n_samples):
        sample = generate_sample(fs, duration, rng)
        X[i, :] = sample["signal"]
        y_state[i] = STATE_TO_INT[sample["state"]]
        y_signal_type[i] = signal_type_to_int[sample["signal_type"]]
        y_jamming_type[i] = jamming_type_to_int[sample["jamming_type"]]

        if (i + 1) % 200 == 0:
            print(f"Generated {i+1}/{n_samples} samples")

    # Save everything to disk
    np.savez(
        out_path,
        X=X,
        y_state=y_state,
        y_signal_type=y_signal_type,
        y_jamming_type=y_jamming_type,
        fs=fs,
        duration=duration,
        signal_types=np.array(SIGNAL_TYPES),
        jamming_types=np.array(JAMMING_TYPES),
    )
    print(f"Saved dataset to {out_path}")


if __name__ == "__main__":
    # Example: build a moderate-sized dataset
    build_dataset(n_samples=3000, fs=10_000, duration=0.01,
                  out_path="data/rf_signals_3k.npz")
