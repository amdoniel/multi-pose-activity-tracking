

"""
Visualize results from fixed split training
Now includes:
- Training curves
- Confusion matrices
- Per-class F1 bar charts (Test & Unseen)
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

SAVE_DIR = "plots_fixed"
os.makedirs(SAVE_DIR, exist_ok=True)

# -----------------------------
# Helpers
# -----------------------------
def plot_training_curves(history):
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training & Validation Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "loss_curve.png"))
    plt.close()

    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Training & Validation Accuracy")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "accuracy_curve.png"))
    plt.close()


def plot_conf_matrix(cm, name):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", xticks_rotation=45, colorbar=True)
    plt.title(f"Confusion Matrix – {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"conf_matrix_{name}.png"))
    plt.close()


def plot_per_class_f1(y_true, y_pred, name, num_classes=11):
    """Compute and plot per-class F1 as bar chart."""
    report = classification_report(
        y_true, y_pred, labels=list(range(num_classes)),
        target_names=[f"Class {i}" for i in range(num_classes)],
        output_dict=True, zero_division=0
    )
    f1_scores = [report[f"Class {i}"]["f1-score"] for i in range(num_classes)]

    plt.bar(range(num_classes), f1_scores, tick_label=[str(i) for i in range(num_classes)])
    plt.ylim(0, 1.0)
    plt.xlabel("Class")
    plt.ylabel("F1 Score")
    plt.title(f"Per-Class F1 – {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"per_class_f1_{name}.png"))
    plt.close()


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    with open("fixed_split_metrics_17.pk", "rb") as f:
        metrics = pickle.load(f)

    history = metrics["history"]
    test_cm  = metrics["test_cm"]
    unseen_cm= metrics["unseen_cm"]

    print("[INFO] Metrics loaded.")
    print("Test Acc:", metrics["test_acc"], "F1:", metrics["test_f1"])
    print("Unseen Acc:", metrics["unseen_acc"], "F1:", metrics["unseen_f1"])

    # curves
    plot_training_curves(history)

    # conf matrices
    plot_conf_matrix(test_cm, "Test")
    plot_conf_matrix(unseen_cm, "Unseen")

    # per-class F1 (needs true labels & preds, not just cm!)
    # quick hack: expand cm back into labels
    def cm_to_labels(cm):
        y_true, y_pred = [], []
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                count = cm[i, j]
                y_true.extend([i] * count)
                y_pred.extend([j] * count)
        return y_true, y_pred

    test_y_true, test_y_pred = cm_to_labels(test_cm)
    unseen_y_true, unseen_y_pred = cm_to_labels(unseen_cm)

    plot_per_class_f1(test_y_true, test_y_pred, "Test", num_classes=test_cm.shape[0])
    plot_per_class_f1(unseen_y_true, unseen_y_pred, "Unseen", num_classes=unseen_cm.shape[0])

    print(f"[OK] Plots saved in '{SAVE_DIR}/'")