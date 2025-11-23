"""
demo_generate_and_classify.py

Generate ONE random RF signal + jamming scenario,
then classify it with:
- RandomForest (hand-crafted features)
- CNN (spectrogram input)

Also show:
- Time-domain waveform
- Spectrogram (as an image)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import joblib
import torch

from dataset import generate_sample  # re-use your existing logic
from features import extract_features
from spectrogram_features import compute_spectrogram
from cnn_model import SpectrogramCNN

STATE_NAMES = ["Normal", "Degraded", "Jammed"]


def load_rf_model(path="models/rf_classifier.joblib"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"RandomForest model not found at {path}. "
            "Re-run train_classical.py to create it."
        )
    clf = joblib.load(path)
    return clf


def load_cnn_model(path="models/cnn_spectrogram.pth", device="cpu"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"CNN model file not found at {path}. "
            "Re-run train_cnn.py to create it."
        )

    checkpoint = torch.load(path, map_location=device)
    input_shape = checkpoint["input_shape"]
    state_dict = checkpoint["model_state_dict"]

    model = SpectrogramCNN(input_shape=input_shape, n_classes=3)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def main():
    # --- Parameters must match your training setup ---
    fs = 10_000
    duration = 0.01
    rng = np.random.default_rng()

    # --- 1. Generate ONE random sample using same logic as training ---
    sample = generate_sample(fs=fs, duration=duration, rng=rng)

    signal = sample["signal"]
    clean_signal = sample["clean_signal"]
    true_state = sample["state"]          # "normal", "degraded", "jammed"
    signal_type = sample["signal_type"]   # "sine", "bpsk", "pulsed"
    jamming_type = sample["jamming_type"] # "none", "noise", "sweep", "burst", "cw"

    print("=== Generated Sample ===")
    print(f"True state:      {true_state.capitalize()}")
    print(f"Signal type:     {signal_type}")
    print(f"Jamming type:    {jamming_type}")

    # --- 2. Load models ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    rf_model = load_rf_model()
    cnn_model = load_cnn_model(device=device)

    # --- 3. RandomForest prediction (hand-crafted features) ---
    feat = extract_features(signal, fs)          # (7,)
    feat_2d = feat.reshape(1, -1)               # (1,7) for sklearn
    rf_pred = rf_model.predict(feat_2d)[0]
    rf_pred_name = STATE_NAMES[rf_pred]

    # Map true_state string to index (0/1/2) for comparison
    state_to_int = {"normal": 0, "degraded": 1, "jammed": 2}
    true_idx = state_to_int[true_state]
    true_name = STATE_NAMES[true_idx]

    # --- 4. CNN prediction (spectrogram) ---
    spec = compute_spectrogram(signal, fs, nperseg=32, noverlap=16)  # (F, T)
    spec_tensor = torch.from_numpy(spec)[None, None, :, :]  # (1,1,F,T)
    spec_tensor = spec_tensor.to(device, dtype=torch.float32)

    with torch.no_grad():
        logits = cnn_model(spec_tensor)
        cnn_pred_idx = int(torch.argmax(logits, dim=1).cpu().item())
        cnn_pred_name = STATE_NAMES[cnn_pred_idx]

    print("\n=== Model Predictions ===")
    print(f"True label:   {true_name}")
    print(f"RF prediction:   {rf_pred_name}")
    print(f"CNN prediction:  {cnn_pred_name}")

    # --- 5. Plot waveform and spectrogram ---
    t = np.linspace(0, duration, len(signal), endpoint=False)

    plt.figure(figsize=(10, 6))

    # Waveform
    plt.subplot(2, 1, 1)
    plt.plot(t * 1e3, signal, label="Jammed signal")
    plt.xlabel("Time [ms]")
    plt.ylabel("Amplitude")
    plt.title(
        f"Waveform | True: {true_name}, RF: {rf_pred_name}, CNN: {cnn_pred_name}\n"
        f"Signal: {signal_type}, Jamming: {jamming_type}"
    )
    plt.grid(True, alpha=0.3)

    # Spectrogram (note: spec is normalized [0,1] with freq/time bins)
    plt.subplot(2, 1, 2)
    plt.imshow(
        spec,
        aspect="auto",
        origin="lower",
        interpolation="nearest"
    )
    plt.colorbar(label="Normalized magnitude")
    plt.xlabel("Time bin")
    plt.ylabel("Frequency bin")
    plt.title("Spectrogram of Jammed Signal")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
