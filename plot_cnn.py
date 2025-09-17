

"""
Visualize CNN-only fixed split results
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

SAVE_DIR = "plots_cnn"
os.makedirs(SAVE_DIR, exist_ok=True)

# -----------------------------
# Helpers
# -----------------------------
def plot_loss_curves(history):
    plt.figure()
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CNN-only: Train vs Val Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "loss_curve.png"))
    plt.close()

def plot_acc_curves(history):
    plt.figure()
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN-only: Train vs Val Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "accuracy_curve.png"))
    plt.close()

def plot_conf_matrix(cm, split_name, num_classes=11):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", xticks_rotation=45, colorbar=True)
    plt.title(f"CNN-only Confusion Matrix ({split_name})")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"conf_matrix_{split_name}.png"))
    plt.close()

def plot_per_class_f1(y_true, y_pred, split_name, num_classes=11):
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    f1s = [report[str(i)]["f1-score"] if str(i) in report else 0.0 for i in range(num_classes)]
    plt.figure(figsize=(10, 5))
    plt.bar(range(num_classes), f1s)
    plt.xlabel("Class")
    plt.ylabel("F1 Score")
    plt.title(f"CNN-only Per-class F1 ({split_name})")
    plt.xticks(range(num_classes))
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"per_class_f1_{split_name}.png"))
    plt.close()
    return f1s

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    with open("fixed_split_metrics_cnn_2.pkl", "rb") as f:
        metrics = pickle.load(f)

    print("[INFO] Metrics loaded.")
    history = metrics["history"]
    test_acc = metrics["test_acc"]
    test_f1  = metrics["test_f1"]
    test_cm  = metrics["test_cm"]
    unseen_acc = metrics["unseen_acc"]
    unseen_f1  = metrics["unseen_f1"]
    unseen_cm  = metrics["unseen_cm"]

    print(f"Test Acc: {test_acc:.4f} F1: {test_f1:.4f}")
    print(f"Unseen Acc: {unseen_acc:.4f} F1: {unseen_f1:.4f}")

    # curves
    plot_loss_curves(history)
    plot_acc_curves(history)

    # confusion matrices
    plot_conf_matrix(test_cm, "Test")
    plot_conf_matrix(unseen_cm, "Unseen")

    # per-class F1
    # Need true labels to calculate per-class F1 → derive from confusion matrix rows
    # Each row sum = true class count
    y_true_test = []
    y_pred_test = []
    for i, row in enumerate(test_cm):
        y_true_test.extend([i] * row.sum())
        for j, c in enumerate(row):
            y_pred_test.extend([j] * c)

    y_true_unseen = []
    y_pred_unseen = []
    for i, row in enumerate(unseen_cm):
        y_true_unseen.extend([i] * row.sum())
        for j, c in enumerate(row):
            y_pred_unseen.extend([j] * c)

    f1_test = plot_per_class_f1(y_true_test, y_pred_test, "Test")
    f1_unseen = plot_per_class_f1(y_true_unseen, y_pred_unseen, "Unseen")

    print("[OK] CNN-only plots saved in 'plots_cnn/'")