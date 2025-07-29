# import torch
# import torch.nn as nn

# class CNNLSTMClassifier(nn.Module):
#     def __init__(self, pose_channels=3, pose_joints=18, imu_features=24, num_classes=11):
#         super(CNNLSTMClassifier, self).__init__()

#         # --- CNN for Pose Sequence (Input: [B, T, J, C]) ---
#         self.pose_cnn = nn.Sequential(
#             nn.Conv2d(in_channels=3, out_channels=32, kernel_size=(3, 3), padding=1),
#             nn.ReLU(),
#             nn.BatchNorm2d(32),
#             nn.MaxPool2d(kernel_size=(2, 2)),

#             nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
#             nn.ReLU(),
#             nn.BatchNorm2d(64),
#             nn.AdaptiveAvgPool2d((1, 1))  # Global pooling
#         )

#         # --- LSTM for IMU Sequence (Input: [B, T, F]) ---
#         self.imu_lstm = nn.LSTM(input_size=imu_features, hidden_size=128, num_layers=2, batch_first=True, bidirectional=True)

#         # --- Fusion + Classifier ---
#         self.fc = nn.Sequential(
#             nn.Linear(64 + 128 * 2, 128),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(128, num_classes)
#         )

#     def forward(self, pose_seq, imu_seq):
#         # pose_seq: [B, T, J, 3] -> transpose to [B, 3, T, J]
#         x_pose = pose_seq.permute(0, 3, 1, 2)  # [B, C, T, J]
#         x_pose = self.pose_cnn(x_pose)         # [B, 64, 1, 1]
#         # x_pose = x_pose.view(x_pose.size(0), -1)  # [B, 64]
#         x_pose = x_pose.reshape(x_pose.size(0), -1)

#         # imu_seq: [B, T, F]
#         x_imu, _ = self.imu_lstm(imu_seq)      # [B, T, 2*128]
#         x_imu = x_imu[:, -1, :]                # Last time step [B, 256]

#         x = torch.cat([x_pose, x_imu], dim=1)  # [B, 64 + 256]
#         out = self.fc(x)                       # [B, num_classes]
#         return out



import torch
import torch.nn as nn

class CNNLSTMClassifier(nn.Module):
    def __init__(self, pose_channels=3, pose_joints=18, imu_features=24, num_classes=11):
        super(CNNLSTMClassifier, self).__init__()

        # --- CNN for Pose Sequence (Input: [B, T, J, C]) ---
        self.pose_cnn = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=(3, 3), padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=(2, 2)),

            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.AdaptiveAvgPool2d((1, 1))  # Global pooling
        )

        # --- LSTM for IMU Sequence (Input: [B, T, F]) ---
        self.imu_lstm = nn.LSTM(input_size=imu_features, hidden_size=128, num_layers=2, batch_first=True, bidirectional=True)

        # --- Fusion + Classifier ---
        self.fc = nn.Sequential(
            nn.Linear(64 + 128 * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, pose_seq, imu_seq):
        # pose_seq: [B, T, J, 3] -> transpose to [B, 3, T, J]
        x_pose = pose_seq.permute(0, 3, 1, 2).contiguous()  # [B, C, T, J]
        x_pose = self.pose_cnn(x_pose)         # [B, 64, 1, 1]
        x_pose = x_pose.reshape(x_pose.size(0), -1)  # [B, 64]

        # imu_seq: [B, T, F]
        x_imu, _ = self.imu_lstm(imu_seq)      # [B, T, 2*128]
        x_imu = x_imu[:, -1, :]                # Last time step [B, 256]

        x = torch.cat([x_pose, x_imu], dim=1)  # [B, 64 + 256]
        out = self.fc(x)                       # [B, num_classes]
        return out