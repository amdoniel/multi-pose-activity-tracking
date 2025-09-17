

"""
IMU-only (DeepLSTM) on MM-Fit (fixed split)
With:
- Downsampling of class 10 (non-activity) during training (in-batch)
- Early stopping (patience=5)
- LR scheduler
- Weight decay
- Label smoothing
- Gradient clipping
- Class weights computed from train distribution
"""

import os, json, pickle
import numpy as np
from typing import Dict, List
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm
import wandb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# --- Model ---
from unimodal.deep_lstm_model import DeepLSTMModel
from data_transforms import Resample
from dataset import SequentialStridedSampler

# -----------------------------
# Config
# -----------------------------
MANIFEST_PATH = "prep/manifest.json"
SENSOR_WINDOW = 250
WINDOW_LENGTH_S = 5
STRIDE_SAMPLES = 30

NUM_CLASSES = 11
BATCH_SIZE  = 32
EPOCHS      = 20
LR          = 1e-3
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Downsampling controls ----
DOWNSAMPLE_NON_ACTIVITY = True
NON_ACTIVITY_CLASS      = 10
DOWN_RATIO              = 0.25   # keep ~25% of class-10

SENSOR_MODALITIES = [
    "sw_l_acc","sw_l_gyr","sw_r_acc","sw_r_gyr",
    "sp_r_acc","sp_r_gyr","eb_l_acc","eb_l_gyr"
]

SPLITS = {
    "train": ["w01","w02","w03","w04","w06","w07","w08","w16","w17","w18"],
    "val": ["w14","w15","w19"],
    "test": ["w09","w10","w11"],
    "unseen_test": ["w00","w05","w12","w13","w20"]
}

# -----------------------------
# Custom IMU-only Dataset
# -----------------------------
class IMUOnlyDataset(torch.utils.data.Dataset):
    def __init__(self, sess, sensor_transform):
        self.sensor_transform = sensor_transform
        self.modalities = {m: np.load(sess["modalities"][m]) for m in SENSOR_MODALITIES}
        self.labels = np.loadtxt(sess["labels"], delimiter=",", dtype=str)
        self.sensor_window_length = SENSOR_WINDOW
        self.window_length = WINDOW_LENGTH_S

        self.ACTIONS = {
            'squats': 0, 'lunges': 1, 'bicep_curls': 2, 'situps': 3, 'pushups': 4,
            'tricep_extensions': 5, 'dumbbell_rows': 6, 'jumping_jacks': 7,
            'dumbbell_shoulder_press': 8, 'lateral_shoulder_raises': 9,
            'non_activity': 10
        }

    def __len__(self):
        first_mod = list(self.modalities.values())[0]
        return first_mod.shape[0] - self.sensor_window_length

    def __getitem__(self, i):
        sample_modalities = {}
        label = 'non_activity'
        reps = 0

        frame = self.modalities[SENSOR_MODALITIES[0]][i, 0]

        for row in self.labels:
            start, end, rep_count, action = int(row[0]), int(row[1]), int(row[2]), row[3]
            if start <= frame < end:
                label, reps = action, rep_count
                break

        for m, data in self.modalities.items():
            start_frame_idx = np.searchsorted(data[:, 0], frame, 'left')
            time_interval_s = (data[(start_frame_idx + 1):, 1] - data[start_frame_idx, 1]) / 1000
            end_frame_idx = np.searchsorted(time_interval_s, self.window_length, 'left') + start_frame_idx + 1
            if end_frame_idx >= data.shape[0]:
                end_frame_idx = data.shape[0] - 1

            x = data[start_frame_idx:end_frame_idx, 2:].T
            if self.sensor_transform:
                x = self.sensor_transform(x)
            sample_modalities[m] = torch.as_tensor(x, dtype=torch.float32)

        return sample_modalities, self.ACTIONS[label], reps

# -----------------------------
# Helpers
# -----------------------------
def load_manifest(path):
    with open(path, "r") as f: 
        return json.load(f)

def to_device_modalities(batch_modalities, device):
    return {k:v.to(device,dtype=torch.float32) for k,v in batch_modalities.items()}

def stack_imu(batch_modalities):
    feats=[]
    for m in SENSOR_MODALITIES:
        x=batch_modalities[m]
        if x.dim()==2: x=x.unsqueeze(0)
        feats.append(x)
    imu_cat=torch.cat(feats,dim=1)       # [B, 24, T]
    imu=imu_cat.permute(0,2,1).contiguous()  # [B, T, 24]
    return imu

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
def run_fixed_split_lstm():
    manifest=load_manifest(MANIFEST_PATH)
    sessions_by_id={s["id"]:s for s in manifest["sessions"]}
    sensor_transform=Resample(SENSOR_WINDOW)

    def build_loader(ids):
        datasets=[IMUOnlyDataset(sessions_by_id[sid],sensor_transform) for sid in ids]
        concat=torch.utils.data.ConcatDataset(datasets)
        return DataLoader(concat,batch_size=BATCH_SIZE,
                          sampler=SequentialStridedSampler(concat, stride=STRIDE_SAMPLES),
                          pin_memory=True,num_workers=0)

    train_loader=build_loader(SPLITS["train"])
    val_loader=build_loader(SPLITS["val"])
    test_loader=build_loader(SPLITS["test"])
    unseen_loader=build_loader(SPLITS["unseen_test"])

    print(f"[INFO] Sizes – Train:{len(train_loader.dataset)}, Val:{len(val_loader.dataset)}, "
          f"Test:{len(test_loader.dataset)}, Unseen:{len(unseen_loader.dataset)}")
    print("Batches per epoch:", len(train_loader))

    model=DeepLSTMModel(input_size=24,hidden_size=64,num_layers=2,num_classes=NUM_CLASSES).to(DEVICE)

    # class weights
    weights = get_class_weights_from_data(train_loader)

    # loss + optim + scheduler
    criterion=nn.CrossEntropyLoss(weight=weights.to(DEVICE), label_smoothing=0.05)
    optimizer=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1, verbose=True
    )

    wandb.init(project="mmfit-fixed-lstm",config={"epochs":EPOCHS,"batch_size":BATCH_SIZE,"lr":LR})
    history={"train_loss":[],"train_acc":[],"val_loss":[],"val_acc":[]}

    # early stopping vars
    best_val_loss=float("inf"); best_state=None
    patience=5; bad_epochs=0

    for ep in range(EPOCHS):
        model.train(); total_loss,correct,total=0,0,0
        pbar=tqdm(train_loader,desc=f"Epoch {ep+1}/{EPOCHS}")
        for modalities_dict,labels,_ in pbar:
            modalities_dict=to_device_modalities(modalities_dict,DEVICE)
            labels=labels.to(DEVICE)
            imu=stack_imu(modalities_dict)

            optimizer.zero_grad()
            logits=model(imu)

            # --- in-batch downsampling of class 10 ---
            if DOWNSAMPLE_NON_ACTIVITY:
                rand=torch.rand(labels.size(0),device=labels.device)
                keep_mask=(labels!=NON_ACTIVITY_CLASS)|(rand<DOWN_RATIO)
                if keep_mask.sum().item()==0:
                    keep_mask=torch.ones_like(labels,dtype=torch.bool)
                logits_used,labels_used=logits[keep_mask],labels[keep_mask]
            else:
                logits_used,labels_used=logits,labels

            loss=criterion(logits_used,labels_used)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()

            total_loss+=loss.item()*labels_used.size(0)
            preds=logits_used.argmax(1)
            correct+=(preds==labels_used).sum().item(); total+=labels_used.size(0)
            pbar.set_postfix({"Loss":f"{loss.item():.4f}","Acc":f"{100*correct/max(total,1):.2f}%"})
        train_loss,train_acc=total_loss/max(total,1),correct/max(total,1)

        # ---- Val ----
        model.eval(); val_loss,val_correct,val_total=0,0,0
        with torch.no_grad():
            for modalities_dict,labels,_ in val_loader:
                modalities_dict=to_device_modalities(modalities_dict,DEVICE)
                imu=stack_imu(modalities_dict)
                logits=model(imu)
                loss=criterion(logits,labels.to(DEVICE))
                preds=logits.argmax(1)
                val_loss+=loss.item()*labels.size(0)
                val_correct+=(preds.cpu()==labels).sum().item(); val_total+=labels.size(0)
        val_loss/=val_total; val_acc=val_correct/val_total
        print(f"Epoch {ep+1}/{EPOCHS} | Train Loss:{train_loss:.4f}, Train Acc:{train_acc:.4f} "
              f"| Val Loss:{val_loss:.4f}, Val Acc:{val_acc:.4f}")
        history["train_loss"].append(train_loss); history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss); history["val_acc"].append(val_acc)
        wandb.log({"epoch":ep+1,"train_loss":train_loss,"train_acc":train_acc,
                   "val_loss":val_loss,"val_acc":val_acc})

        scheduler.step(val_loss)

        # early stopping
        if val_loss<best_val_loss:
            best_val_loss=val_loss; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
            bad_epochs=0
        else:
            bad_epochs+=1
            if bad_epochs>=patience:
                print(f"Early stopping at epoch {ep+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- Final Eval ----
    def evaluate(loader,name):
        y_true,y_pred=[],[]
        with torch.no_grad():
            for modalities_dict,labels,_ in loader:
                imu=stack_imu(to_device_modalities(modalities_dict,DEVICE))
                preds=model(imu).argmax(1).cpu().numpy()
                y_pred.extend(preds); y_true.extend(labels.numpy())
        acc=accuracy_score(y_true,y_pred); f1=f1_score(y_true,y_pred,average="weighted")
        cm=confusion_matrix(y_true,y_pred); class_dist=dict(Counter(y_true))
        print(f"[{name}] Acc:{acc:.4f}|F1:{f1:.4f}")
        return acc,f1,cm,class_dist

    test_acc,test_f1,test_cm,test_dist=evaluate(test_loader,"Test")
    unseen_acc,unseen_f1,unseen_cm,unseen_dist=evaluate(unseen_loader,"Unseen")

    with open("fixed_split_metrics_lstm_3.pkl","wb") as f:
        pickle.dump({
            "history":history,
            "test_acc":test_acc,"test_f1":test_f1,"test_cm":test_cm,"test_class_dist":test_dist,
            "unseen_acc":unseen_acc,"unseen_f1":unseen_f1,"unseen_cm":unseen_cm,"unseen_class_dist":unseen_dist
        },f)
    print("[OK] IMU-only fixed split training complete → metrics saved.")

if __name__=="__main__":
    run_fixed_split_lstm()