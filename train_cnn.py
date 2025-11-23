"""
train_cnn.py

Train a CNN on spectrograms of RF signals to classify:
Normal / Degraded / Jammed.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from spectrogram_features import batch_compute_spectrograms
from cnn_model import SpectrogramCNN


def main():
    # -------- 1. Load dataset --------
    data = np.load("data/rf_signals_3k.npz")
    X = data["X"]              # (N, time_points)
    y = data["y_state"]        # (N,)
    fs = data["fs"].item()

    print("Loaded dataset:", X.shape, "labels:", y.shape)
    print("Sampling rate:", fs)

    # -------- 2. Spectrograms --------
    print("Computing spectrograms...")
    X_spec = batch_compute_spectrograms(X, fs, nperseg=32, noverlap=16)
    # X_spec: (N, 1, F, T)
    print("Spectrograms shape:", X_spec.shape)

    # Train/val/test split: 60/20/20
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_spec, y, test_size=0.4, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print("Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)

    # Convert to torch tensors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train)
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)
    X_test_t = torch.from_numpy(X_test)
    y_test_t = torch.from_numpy(y_test)

    # Datasets & loaders
    batch_size = 64

    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds = TensorDataset(X_val_t, y_val_t)
    test_ds = TensorDataset(X_test_t, y_test_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # -------- 3. Model, loss, optimizer --------
    _, _, F, T = X_spec.shape
    input_shape = (1, F, T)

    model = SpectrogramCNN(input_shape=input_shape, n_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # -------- 4. Training loop --------
    num_epochs = 12

    for epoch in range(1, num_epochs + 1):
        # --- train ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(device, dtype=torch.float32)
            yb = yb.to(device, dtype=torch.long)

            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)

            preds = outputs.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # --- validation ---
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss_sum = 0.0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, dtype=torch.float32)
                yb = yb.to(device, dtype=torch.long)

                outputs = model(xb)
                loss = criterion(outputs, yb)
                val_loss_sum += loss.item() * xb.size(0)

                preds = outputs.argmax(dim=1)
                val_correct += (preds == yb).sum().item()
                val_total += yb.size(0)

        val_loss = val_loss_sum / val_total
        val_acc = val_correct / val_total

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.3f}"
        )

    # -------- 5. Test evaluation --------
    model.eval()
    all_preds = []
    all_true = []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device, dtype=torch.float32)
            yb = yb.to(device, dtype=torch.long)

            outputs = model(xb)
            preds = outputs.argmax(dim=1)

            all_preds.append(preds.cpu().numpy())
            all_true.append(yb.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_true = np.concatenate(all_true)

    test_acc = accuracy_score(all_true, all_preds)
    print("\nTest accuracy (CNN):", test_acc)

    print("\nClassification report (CNN):")
    print(classification_report(all_true, all_preds,
                                target_names=["Normal", "Degraded", "Jammed"]))

    cm = confusion_matrix(all_true, all_preds)
    print("Confusion matrix:")
    print(cm)
    
    # Save trained CNN model + input_shape
    import os
    os.makedirs("models", exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_shape": input_shape,
        },
        "models/cnn_spectrogram.pth",
    )
    print("Saved CNN model to models/cnn_spectrogram.pth")



if __name__ == "__main__":
    main()
