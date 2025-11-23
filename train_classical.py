"""
train_classical.py

Train a RandomForest classifier on extracted RF signal features
to classify:
- Normal (0)
- Degraded (1)
- Jammed (2)
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib 
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import matplotlib.pyplot as plt
import seaborn as sns

from features import batch_extract_features


def main():
    # Load dataset from file
    data = np.load("data/rf_signals_3k.npz")
    X = data["X"]
    y = data["y_state"]
    fs = data["fs"].item()

    print("Dataset loaded:", X.shape, "labels:", y.shape)

    # Extract features
    print("Extracting features...")
    X_feat = batch_extract_features(X, fs)
    print("Feature matrix shape:", X_feat.shape)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_feat, y, test_size=0.25, random_state=42, stratify=y
    )

    # Train RF model
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Degraded", "Jammed"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Degraded", "Jammed"],
                yticklabels=["Normal", "Degraded", "Jammed"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix — RandomForest")
    plt.tight_layout()
    plt.show()
    
    # Save the trained RandomForest model
    import os
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, "models/rf_classifier.joblib")
    print("Saved RandomForest model to models/rf_classifier.joblib")



if __name__ == "__main__":
    main()
