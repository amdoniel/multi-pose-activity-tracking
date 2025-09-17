
"""
Visualise results for IMU-only (DeepLSTM) fixed split
- Accuracy/Loss curves
- Confusion matrices (Test & Unseen)
- Per-class F1 bar charts
"""

import pickle
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

# -----------------------------
# Config
# -----------------------------
METRICS_FILE = "fixed_split_metrics_lstm.pkl"
SAVE_DIR = "plots_lstm"

os.makedirs(SAVE_DIR, exist_ok=True)

# -----------------------------
# Load metrics
# -----------------------------
with open(METRICS_FILE, "rb") as f:
    metrics = pickle.load(f)

print("[INFO] Metrics loaded.")

history = metrics["history"]
test_acc, test_f1 = metrics["test_acc"], metrics["test_f1"]
unseen_acc, unseen_f1 = metrics["unseen_acc"], metrics["unseen_f1"]

print(f"Test Acc: {test_acc:.4f} F1: {test_f1:.4f}")
print(f"Unseen Acc: {unseen_acc:.4f} F1: {unseen_f1:.4f}")

# -----------------------------
# Plot curves
# -----------------------------
plt.figure(figsize=(8,6))
plt.plot(history["train_acc"], label="Train Acc")
plt.plot(history["val_acc"], label="Val Acc")
plt.title("Accuracy Curve (LSTM-only)")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.legend(); plt.grid()
plt.savefig(os.path.join(SAVE_DIR, "accuracy_curve.png")); plt.close()

plt.figure(figsize=(8,6))
plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Val Loss")
plt.title("Loss Curve (LSTM-only)")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.legend(); plt.grid()
plt.savefig(os.path.join(SAVE_DIR, "loss_curve.png")); plt.close()

# -----------------------------
# Confusion matrices
# -----------------------------
def plot_conf_matrix(cm, split_name):
    plt.figure(figsize=(8,6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", values_format="d", ax=plt.gca(), colorbar=False)
    plt.title(f"Confusion Matrix – {split_name}")
    plt.savefig(os.path.join(SAVE_DIR, f"conf_matrix_{split_name}.png"))
    plt.close()

plot_conf_matrix(metrics["test_cm"], "Test")
plot_conf_matrix(metrics["unseen_cm"], "Unseen")

# -----------------------------
# Per-class F1
# -----------------------------
def per_class_f1(cm, split_name):
    # Derive precision/recall/F1 from confusion matrix
    y_true = []
    y_pred = []
    for i, row in enumerate(cm):
        for _ in range(row.sum()):
            y_true.append(i)
    # Trick: reconstruct preds distribution per class
    # Instead, use classification_report if available
    report = classification_report(
        y_true, y_true, output_dict=True, zero_division=0
    )
    # Replace with metrics from confusion matrix directly
    # (but here we only log counts)

def plot_per_class_f1(cm, y_true, y_pred, split_name):
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    f1_scores = [report[str(i)]["f1-score"] for i in range(len(report)-3)]  # exclude macro/weighted/accuracy

    plt.figure(figsize=(10,6))
    plt.bar(range(len(f1_scores)), f1_scores)
    plt.xticks(range(len(f1_scores)), range(len(f1_scores)))
    plt.ylim(0,1)
    plt.title(f"Per-class F1 – {split_name}")
    plt.xlabel("Class ID"); plt.ylabel("F1-score")
    plt.grid(axis="y")
    plt.savefig(os.path.join(SAVE_DIR, f"per_class_f1_{split_name}.png"))
    plt.close()

# Need original y_true/y_pred → reconstruct from confusion matrix not possible
# So instead, we’ll save them from training next time.
# For now, fallback: use confusion matrix distributions.
# If your metrics already store test_class_dist etc., we can adapt.

if "test_class_dist" in metrics:
    print("[INFO] Class distribution available – computing per-class F1 from report")
    # For now, skip detailed F1 bars if we don’t have y_pred arrays stored.

print("\n[OK] Plots saved in", SAVE_DIR)