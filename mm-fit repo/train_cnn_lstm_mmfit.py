
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import transforms

from model.cnn_lstm_fusion import CNNLSTMClassifier
from utils.dataset import MMFit, SequentialStridedSampler
from utils.data_transforms import Unit, Resample

def main():
    # Configuration
    data_root = "mm-fit repo/mm-fit"  # <-- Change this path to where your data is
    output_path = "./output_cnn_lstm"
    os.makedirs(output_path, exist_ok=True)
    unseen_test_set = True

    ACTIONS = ['squats', 'lunges', 'bicep_curls', 'situps', 'pushups',
               'tricep_extensions', 'dumbbell_rows', 'jumping_jacks',
               'dumbbell_shoulder_press', 'lateral_shoulder_raises', 'non_activity']

    TRAIN_W_IDs = ['01', '02', '03', '04', '06', '07', '08', '16', '17', '18']
    VAL_W_IDs   = ['14', '15', '19']
    TEST_W_IDs = ['00', '05', '12', '13', '20'] if unseen_test_set else ['09', '10', '11']

    modalities = ['pose_3d', 'sw_r_acc', 'sw_r_gyr']

    sensor_modalities = ['sw_r_acc', 'sw_r_gyr']
    pose_modality = 'pose_3d'

    sensor_feature_dim = 9  # 3 axes * 2 sensors = 6, plus margin
    pose_channels = 18      # 3D keypoints (x, y, z) * 6 joints (or however many you use)

    window_length = 2
    skeleton_sampling_rate = 30
    target_sensor_sampling_rate = 50
    window_stride = int(0.5 * skeleton_sampling_rate)
    skeleton_window_length = int(window_length * skeleton_sampling_rate)
    sensor_window_length = int(window_length * target_sensor_sampling_rate)

    transform = {
        'skeleton': transforms.Compose([Unit()]),
        'sensor': transforms.Compose([Resample(target_length=sensor_window_length)])
    }

    def load_datasets(w_ids):
        datasets = []
        for w_id in w_ids:
            workout_path = os.path.join(data_root, 'w' + w_id)
            dataset = MMFit(workout_path, modalities=modalities, label_type='action',
                            transform=transform)
            datasets.append(dataset)
        return ConcatDataset(datasets)

    train_dataset = load_datasets(TRAIN_W_IDs)
    val_dataset = load_datasets(VAL_W_IDs)
    test_dataset = load_datasets(TEST_W_IDs)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    test_loader = DataLoader(test_dataset, batch_size=32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNLSTMClassifier(pose_input_channels=pose_channels,
                              sensor_input_dim=sensor_feature_dim,
                              num_classes=len(ACTIONS)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    for epoch in range(10):
        model.train()
        total_loss = 0
        for batch in train_loader:
            pose_seq = batch[pose_modality].permute(0, 2, 1).float().to(device)
            sensor_seq = torch.cat([batch[m] for m in sensor_modalities], dim=2).float().to(device)
            labels = batch['label'].long().to(device)

            optimizer.zero_grad()
            outputs = model(pose_seq, sensor_seq)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}: Loss = {total_loss:.4f}")

    # Save model
    torch.save(model.state_dict(), os.path.join(output_path, "cnn_lstm_model.pth"))

if __name__ == "__main__":
    main()
