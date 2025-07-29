# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader
# from model.cnn_lstm import CNNLSTMClassifier
# from utils.opt.dataset import MMFit
# from utils import utils

# # Set device
# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# print(f"Using device: {device}")

# # Load dataset
# modality_filepaths = {
# #     "pose_3d": "mm-fit-master/mm-fit/w00/w00_pose_3d.npy",
# #     "eb_l_acc": "mm-fit-master/mm-fit/w00/w00_eb_l_acc.npy",
# #     "eb_l_gyr": "mm-fit-master/mm-fit/w00/w00_eb_l_gyr.npy",
# #     "sp_r_acc": "mm-fit-master/mm-fit/w00/w00_sp_r_acc.npy",
# #     "sp_r_gyr": "mm-fit-master/mm-fit/w00/w00_sp_r_gyr.npy",
# #     "sw_l_acc": "mm-fit-master/mm-fit/w00/w00_sw_l_acc.npy",
# #     "sw_l_gyr": "mm-fit-master/mm-fit/w00/w00_sw_l_gyr.npy",
# #     "sw_r_acc": "mm-fit-master/mm-fit/w00/w00_sw_r_acc.npy",
# #     "sw_r_gyr": "mm-fit-master/mm-fit/w00/w00_sw_r_gyr.npy",
# # }

#     "pose_3d": "mm-fit/w00/w00_pose_3d.npy",

#     "eb_l_acc": "mm-fit/w00/w00_eb_l_acc.npy",
#     "eb_l_gyr": "mm-fit/w00/w00_eb_l_gyr.npy",

#     "sp_r_acc": "mm-fit/w00/w00_sp_r_acc.npy",
#     "sp_r_gyr": "mm-fit/w00/w00_sp_r_gyr.npy",

#     "sw_l_acc": "mm-fit/w00/w00_sw_l_acc.npy",
#     "sw_l_gyr": "mm-fit/w00/w00_sw_l_gyr.npy",

#     "sw_r_acc": "mm-fit/w00/w00_sw_r_acc.npy",
#     "sw_r_gyr": "mm-fit/w00/w00_sw_r_gyr.npy",
# }

# label_path = "mm-fit/w00/w00_labels.csv"

# def identity_transform(x): return x

# dataset = MMFit(
#     modality_filepaths=modality_filepaths,
#     label_path=label_path,
#     window_length=5,
#     skeleton_window_length=150,
#     sensor_window_length=250,
#     skeleton_transform=identity_transform,
#     sensor_transform=identity_transform
# )

# print("Loaded modalities:")
# for k, v in dataset.modalities.items():
#     if v is None:
#         print(f"❌ {k} = None (missing or failed to load)")
#     else:
#         print(f"✅ {k} = {v.shape}")


# loader = DataLoader(dataset, batch_size=4, shuffle=True)

# # Load model
# model = CNNLSTMClassifier().to(device)
# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# # Train for 1 epoch
# model.train()
# for batch in loader:
#     pose = batch["pose_seq"].to(device)
#     imu = batch["imu_seq"].to(device)
#     labels = batch["label"].to(device)

#     outputs = model(pose, imu)
#     loss = criterion(outputs, labels)

#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()

#     print("Loss:", loss.item())
#     break  # just one batch for now

# --------------------------------------------------------------------------------------------

# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader
# from model.cnn_lstm import CNNLSTMClassifier
# from utils.opt.dataset import MMFit
# from utils import utils

# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# modality_filepaths = {
#     "pose_3d": "mm-fit/w00/w00_pose_3d.npy",

#     "eb_l_acc": "mm-fit/w00/w00_eb_l_acc.npy",
#     "eb_l_gyr": "mm-fit/w00/w00_eb_l_gyr.npy",

#     "sp_r_acc": "mm-fit/w00/w00_sp_r_acc.npy",
#     "sp_r_gyr": "mm-fit/w00/w00_sp_r_gyr.npy",

#     "sw_l_acc": "mm-fit/w00/w00_sw_l_acc.npy",
#     "sw_l_gyr": "mm-fit/w00/w00_sw_l_gyr.npy",

#     "sw_r_acc": "mm-fit/w00/w00_sw_r_acc.npy",
#     "sw_r_gyr": "mm-fit/w00/w00_sw_r_gyr.npy",
# }
# label_path = "mm-fit/w00/w00_labels.csv"

# def identity_transform(x): return x

# dataset = MMFit(
#     modality_filepaths=modality_filepaths,
#     label_path=label_path,
#     window_length=5,
#     skeleton_window_length=150,
#     sensor_window_length=250,
#     skeleton_transform=identity_transform,
#     sensor_transform=identity_transform
# )
# loader = DataLoader(dataset, batch_size=4, shuffle=True)

# model = CNNLSTMClassifier().to(device)
# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# for batch in loader:
#     pose = batch["pose_seq"].to(device)
#     imu = batch["imu_seq"].to(device)
#     labels = batch["label"].to(device)

#     outputs = model(pose, imu)
#     loss = criterion(outputs, labels)

#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()

#     print("Backward pass successful. Loss:", loss.item())
#     break  # just one batch for test



# --------------------------------------------------------------------------

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from model.cnn_lstm import CNNLSTMClassifier
from utils.opt.dataset import MMFit
from utils import utils

# Device setup
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# Modality paths
modality_filepaths = {
    "pose_3d": "mm-fit/w00/w00_pose_3d.npy",

    "eb_l_acc": "mm-fit/w00/w00_eb_l_acc.npy",
    "eb_l_gyr": "mm-fit/w00/w00_eb_l_gyr.npy",

    "sp_r_acc": "mm-fit/w00/w00_sp_r_acc.npy",
    "sp_r_gyr": "mm-fit/w00/w00_sp_r_gyr.npy",

    "sw_l_acc": "mm-fit/w00/w00_sw_l_acc.npy",
    "sw_l_gyr": "mm-fit/w00/w00_sw_l_gyr.npy",

    "sw_r_acc": "mm-fit/w00/w00_sw_r_acc.npy",
    "sw_r_gyr": "mm-fit/w00/w00_sw_r_gyr.npy",
}

label_path = "mm-fit/w00/w00_labels.csv"

def identity_transform(x): return x

# Dataset and loader
full_dataset = MMFit(
    modality_filepaths=modality_filepaths,
    label_path=label_path,
    window_length=5,
    skeleton_window_length=150,
    sensor_window_length=250,
    skeleton_transform=identity_transform,
    sensor_transform=identity_transform
)

# Split into train and val
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8)

# Model
model = CNNLSTMClassifier().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training loop
train_losses, val_losses, val_accuracies = [], [], []
num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    running_loss = 0
    for batch in train_loader:
        pose = batch["pose_seq"].to(device)
        imu = batch["imu_seq"].to(device)
        labels = batch["label"].to(device)

        outputs = model(pose, imu)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    avg_train_loss = running_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # Validation
    model.eval()
    val_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for batch in val_loader:
            pose = batch["pose_seq"].to(device)
            imu = batch["imu_seq"].to(device)
            labels = batch["label"].to(device)

            outputs = model(pose, imu)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = outputs.max(1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_val_loss = val_loss / len(val_loader)
    accuracy = correct / total
    val_losses.append(avg_val_loss)
    val_accuracies.append(accuracy)

    print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val Acc: {accuracy:.4f}")

# Plot loss and accuracy
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.title('Loss per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(val_accuracies, label='Val Accuracy')
plt.title('Validation Accuracy per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()