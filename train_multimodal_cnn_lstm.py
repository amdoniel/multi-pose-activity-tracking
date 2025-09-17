

"""
 CNN+LSTM fusion model on MM-Fit with fixed split
With:
- Downsampling of class 10 (non-activity) during training (in-batch)
- Early stopping (patience=5)
- LR scheduler
- Weight decay
- Label smoothing
- Gradient clipping
- Class weights computed from train distribution
"""

import os
import json
import pickle
import numpy as np
from typing import Dict, List
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

# --- Model ---
from deep_bilstm_model import DeepBiLSTMFusionModel
# --- Dataset ---
from dataset import MMFit, SequentialStridedSampler
from data_transforms import Resample

# -----------------------------
# Config
# -----------------------------
MANIFEST_PATH = "prep/manifest.json"

SKELETON_WINDOW = 150
SENSOR_WINDOW   = 250
WINDOW_LENGTH_S = 5
STRIDE_SAMPLES  = 30

NUM_CLASSES     = 11
BATCH_SIZE      = 32
EPOCHS          = 25
LR              = 1e-3
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Downsampling controls ----
DOWNSAMPLE_NON_ACTIVITY = True
NON_ACTIVITY_CLASS      = 10
DOWN_RATIO              = 0.25   # try 0.1 or 0.5 to tune

POSE_KEY = "pose_3d"
SENSOR_MODALITIES = [
    "sw_l_acc", "sw_l_gyr",
    "sw_r_acc", "sw_r_gyr",
    "sp_r_acc", "sp_r_gyr",
    "eb_l_acc", "eb_l_gyr",
]

SPLITS = {
    "train": ["w01", "w02", "w03", "w04", "w06", "w07", "w08", "w16", "w17", "w18"],
    "val":   ["w14", "w15", "w19"],
    "test":  ["w09", "w10", "w11"],
    "unseen_test": ["w00", "w05", "w12", "w13", "w20"],
}

# -----------------------------
# Helpers
# -----------------------------
def load_manifest(path: str):
    with open(path, "r") as f:
        return json.load(f)

def make_dataset_for_sessions(session_ids: List[str],
                              sessions_by_id: Dict[str, Dict],
                              skeleton_transform,
                              sensor_transform) -> ConcatDataset:
    datasets = []
    for sid in session_ids:
        sess = sessions_by_id[sid]
        label_path = sess.get("labels", None)
        if label_path is None:
            raise FileNotFoundError(f"No label file found for {sid}")
        datasets.append(
            MMFit(
                modality_filepaths=sess["modalities"],
                label_path=label_path,
                window_length=WINDOW_LENGTH_S,
                skeleton_window_length=SKELETON_WINDOW,
                sensor_window_length=SENSOR_WINDOW,
                skeleton_transform=skeleton_transform,
                sensor_transform=sensor_transform,
            )
        )
    return ConcatDataset(datasets)

def stack_modalities_to_pose_imu(batch_modalities: Dict[str, torch.Tensor]):
    pose = batch_modalities[POSE_KEY]
    if pose.dim() == 3:
        pose = pose.unsqueeze(0)
    if pose.shape[-1] == 17:
        pose = pose[:, :, :, 1:]  # drop root joint → 16
    imu_feats = []
    for m in SENSOR_MODALITIES:
        x = batch_modalities[m]
        if x.dim() == 2:
            x = x.unsqueeze(0)
        imu_feats.append(x)
    imu_cat = torch.cat(imu_feats, dim=1)        # [B, 24, 250]
    imu = imu_cat.permute(0, 2, 1).contiguous()  # [B, 250, 24]
    return pose, imu

def to_device_modalities(batch_modalities, device):
    return {k: v.to(device, dtype=torch.float32) for k, v in batch_modalities.items()}

def get_class_weights_from_data(loader):
    """Compute inverse-frequency class weights from a loader."""
    all_labels = []
    for _, labels, _ in loader:
        all_labels.extend(labels.numpy())
    counts = np.bincount(all_labels, minlength=NUM_CLASSES)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * NUM_CLASSES
    return torch.tensor(weights, dtype=torch.float32)

# -----------------------------
# Training
# -----------------------------
def run_fixed_split():
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

    manifest = load_manifest(MANIFEST_PATH)
    sessions_by_id = {s["id"]: s for s in manifest["sessions"]}

    skeleton_transform = Resample(SKELETON_WINDOW)
    sensor_transform   = Resample(SENSOR_WINDOW)

    # datasets
    train_ds = make_dataset_for_sessions(SPLITS["train"], sessions_by_id, skeleton_transform, sensor_transform)
    val_ds   = make_dataset_for_sessions(SPLITS["val"], sessions_by_id, skeleton_transform, sensor_transform)
    test_ds  = make_dataset_for_sessions(SPLITS["test"], sessions_by_id, skeleton_transform, sensor_transform)
    unseen_ds= make_dataset_for_sessions(SPLITS["unseen_test"], sessions_by_id, skeleton_transform, sensor_transform)

    print("\n[INFO] Dataset sizes:")
    print(f"  Train: {len(train_ds)}")
    print(f"  Val:   {len(val_ds)}")
    print(f"  Test:  {len(test_ds)}")
    print(f"  Unseen:{len(unseen_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=SequentialStridedSampler(train_ds, STRIDE_SAMPLES),
                              pin_memory=True, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE,
                              sampler=SequentialStridedSampler(val_ds, STRIDE_SAMPLES),
                              pin_memory=True, num_workers=0)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE,
                              sampler=SequentialStridedSampler(test_ds, STRIDE_SAMPLES),
                              pin_memory=True, num_workers=0)
    unseen_loader= DataLoader(unseen_ds, batch_size=BATCH_SIZE,
                              sampler=SequentialStridedSampler(unseen_ds, STRIDE_SAMPLES),
                              pin_memory=True, num_workers=0)

    print("Sampler length (train):", len(train_loader.sampler))
    print("Batches per epoch:", len(train_loader))

    # model
    model = DeepBiLSTMFusionModel(num_classes=NUM_CLASSES).to(DEVICE)

    # per-class weights from training distribution
    weights = get_class_weights_from_data(train_loader)

    criterion = nn.CrossEntropyLoss(weight=weights.to(DEVICE), label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1, verbose=True
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    # early stopping vars
    best_val_loss = float("inf")
    best_state = None
    patience = 5  # extended patience
    bad_epochs = 0

    # ---- Train ----
    for ep in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {ep+1}/{EPOCHS}")
        for modalities_dict, labels, _ in pbar:
            modalities_dict = to_device_modalities(modalities_dict, DEVICE)
            labels = labels.to(DEVICE, dtype=torch.long)

            pose, imu = stack_modalities_to_pose_imu(modalities_dict)

            optimizer.zero_grad()
            logits = model(pose, imu)

            # downsample class 10 in-batch
            if DOWNSAMPLE_NON_ACTIVITY:
                rand = torch.rand(labels.size(0), device=labels.device)
                keep_mask = (labels != NON_ACTIVITY_CLASS) | (rand < DOWN_RATIO)
                if keep_mask.sum().item() == 0:
                    keep_mask = torch.ones_like(labels, dtype=torch.bool)
                logits_used = logits[keep_mask]
                labels_used = labels[keep_mask]
            else:
                logits_used, labels_used = logits, labels

            loss = criterion(logits_used, labels_used)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * labels_used.size(0)
            preds = logits_used.argmax(dim=1)
            correct += (preds == labels_used).sum().item()
            total += labels_used.size(0)

            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{100*correct/max(total,1):.2f}%"})

        train_loss = total_loss / max(total, 1)
        train_acc  = correct / max(total, 1)

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for modalities_dict, labels, _ in val_loader:
                modalities_dict = to_device_modalities(modalities_dict, DEVICE)
                pose, imu = stack_modalities_to_pose_imu(modalities_dict)

                logits = model(pose, imu)
                loss = criterion(logits, labels.to(DEVICE))
                preds = logits.argmax(dim=1)

                val_loss += loss.item() * labels.size(0)
                val_correct += (preds.cpu() == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_acc  = val_correct / val_total

        print(f"Epoch {ep+1}/{EPOCHS} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} "
              f"| Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        scheduler.step(val_loss)

        # early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {ep+1}")
                break

    # restore best
    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- Final Eval ----
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

    def evaluate(loader, split_name):
        y_true, y_pred = [], []
        with torch.no_grad():
            for modalities_dict, labels, _ in loader:
                modalities_dict = to_device_modalities(modalities_dict, DEVICE)
                pose, imu = stack_modalities_to_pose_imu(modalities_dict)
                logits = model(pose, imu)
                preds = logits.argmax(dim=1).cpu().numpy()
                y_pred.extend(preds.tolist())
                y_true.extend(labels.numpy().tolist())
        acc = accuracy_score(y_true, y_pred)
        f1  = f1_score(y_true, y_pred, average="weighted")
        cm  = confusion_matrix(y_true, y_pred)
        class_dist = dict(Counter(y_true))
        print(f"[{split_name}] Acc: {acc:.4f} | F1: {f1:.4f}")
        return acc, f1, cm, class_dist

    test_acc, test_f1, test_cm, test_dist = evaluate(test_loader, "Test")
    unseen_acc, unseen_f1, unseen_cm, unseen_dist = evaluate(unseen_loader, "Unseen Test")

    with open("fixed_split_metrics.pkl", "wb") as f:
        pickle.dump({
            "history": history,
            "test_acc": test_acc,
            "test_f1": test_f1,
            "test_cm": test_cm,
            "test_class_dist": test_dist,
            "unseen_acc": unseen_acc,
            "unseen_f1": unseen_f1,
            "unseen_cm": unseen_cm,
            "unseen_class_dist": unseen_dist,
        }, f)

    print("\n[OK] Fixed split training complete. Metrics → fixed_split_metrics.pkl")


if __name__ == "__main__":
    run_fixed_split()