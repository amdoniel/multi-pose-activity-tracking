import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import MMFitDataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os


def collate_pad_pose(batch):
    from torch.nn.utils.rnn import pad_sequence

    poses, sensors, labels = zip(*batch)

    # Pad pose tensors
    padded_poses = pad_sequence(poses, batch_first=True)  # shape: [B, T, D]

    dummy_sensors = torch.zeros(len(batch), 1)  # not used
    labels = torch.stack(labels)

    return padded_poses, dummy_sensors, labels


# --- Config ---
pkl_path = 'all_windows_pose_cleaned.pkl'  # use the filtered pose-only dataset
batch_size = 16
num_epochs = 50
learning_rate = 0.001
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Load dataset ---
dataset = MMFitDataset(pkl_path, use_pose=True, use_sensor=False)
label_map = dataset.label_to_idx
num_classes = len(label_map)
print("Label to index mapping:", label_map)

# --- Train-validation split ---
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_pad_pose)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_pad_pose)

# --- CNN model for pose-only input ---
class PoseCNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(PoseCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, 256, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.5)
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # [B, D, T]
        x = self.features(x)
        return self.classifier(x)

# --- Initialize model ---
sample_pose, _, _ = dataset[0]
input_dim = sample_pose.shape[1]
model = PoseCNN(input_dim, num_classes).to(device)

# --- Class weights for loss ---
label_list = [dataset[i][2].item() for i in range(len(dataset))]
class_weights = compute_class_weight('balanced', classes=np.unique(label_list), y=label_list)
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

# --- Training setup ---
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

train_losses = []
train_accuracies = []

# --- Training loop ---
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    all_train_preds = []
    all_train_labels = []

    for pose, _, label in train_loader:
        pose = pose.to(device)
        pose += torch.randn_like(pose) * 0.01  # add small Gaussian noise
        label = label.to(device)

        outputs = model(pose)
        loss = criterion(outputs, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)
        all_train_preds.extend(preds.cpu().numpy())
        all_train_labels.extend(label.cpu().numpy())

    train_acc = accuracy_score(all_train_labels, all_train_preds)
    train_losses.append(total_loss)
    train_accuracies.append(train_acc)

    # Validation
    model.eval()
    val_preds = []
    val_labels = []
    with torch.no_grad():
        for pose, _, label in val_loader:
            pose = pose.to(device)
            outputs = model(pose)
            pred = torch.argmax(outputs, dim=1)
            val_preds.extend(pred.cpu().numpy())
            val_labels.extend(label.numpy())

    val_acc = accuracy_score(val_labels, val_preds)
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {total_loss:.4f} - Train Acc: {train_acc:.4f} - Val Acc: {val_acc:.4f}")

# --- Evaluation on validation set ---
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for pose, _, label in val_loader:
        pose = pose.to(device)
        outputs = model(pose)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(label.numpy())

# Metrics
acc = accuracy_score(all_labels, all_preds)
report = classification_report(all_labels, all_preds, target_names=list(label_map.keys()))
conf_matrix = confusion_matrix(all_labels, all_preds)

print(f"\nFinal Validation Accuracy: {acc:.4f}")
print("Classification Report:\n", report)

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=list(label_map.keys()),
            yticklabels=list(label_map.keys()))
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("cnn_confusion_matrix.png")
plt.close()

torch.save(model.state_dict(), "cnn_pose_model.pth")
np.save("cnn_preds.npy", all_preds)
np.save("cnn_labels.npy", all_labels)

# Plot loss and accuracy curves
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Loss')
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Accuracy')
plt.title("Training Accuracy (epoch-wise)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.savefig("cnn_training_curves.png")
plt.close()

print("CNN-only training complete.")