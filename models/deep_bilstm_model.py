
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F

# # class DeepBiLSTMFusionModel(nn.Module):
# #     def __init__(self, num_classes=11):
# #         super(DeepBiLSTMFusionModel, self).__init__()

# #         # Pose CNN Branch
# #         self.pose_net = nn.Sequential(
# #             nn.Conv2d(3, 64, kernel_size=3, padding=1),
# #             nn.BatchNorm2d(64),
# #             nn.ReLU(),
# #             nn.Conv2d(64, 128, kernel_size=3, padding=1),
# #             nn.BatchNorm2d(128),
# #             nn.ReLU(),
# #             nn.Conv2d(128, 256, kernel_size=3, padding=1),
# #             nn.BatchNorm2d(256),
# #             nn.ReLU(),
# #             nn.AdaptiveAvgPool2d((1, 1))  # Output: [B, 256, 1, 1]
# #         )

# #         # IMU BiLSTM Branch with LayerNorm
# #         self.imu_lstm = nn.LSTM(input_size=18, hidden_size=64, num_layers=2,
# #                                 batch_first=True, dropout=0.3, bidirectional=True)
# #         self.imu_ln = nn.LayerNorm(128)  # Output size after BiLSTM: 64 * 2

# #         # Fusion
# #         self.fc1 = nn.Linear(256 + 128, 256)
# #         self.dropout = nn.Dropout(0.5)
# #         self.fc2 = nn.Linear(256, num_classes)

# #     def forward(self, pose, imu):
# #         # Pose: [B, 150, 18, 3] → [B, 3, 150, 18]
# #         x_pose = pose.permute(0, 3, 1, 2)
# #         x_pose = self.pose_net(x_pose).squeeze(-1).squeeze(-1)  # [B, 256]

# #         # IMU: [B, 250, 18]
# #         x_imu, _ = self.imu_lstm(imu)
# #         x_imu = x_imu[:, -1, :]  # Last timestep [B, 128]
# #         x_imu = self.imu_ln(x_imu)

# #         # Fusion
# #         x = torch.cat((x_pose, x_imu), dim=1)  # [B, 384]
# #         x = F.relu(self.fc1(x))
# #         x = self.dropout(x)
# #         return self.fc2(x)



import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_output):
        # lstm_output: [B, T, H]
        weights = self.attn(lstm_output).squeeze(-1)  # [B, T]
        weights = F.softmax(weights, dim=1)           # [B, T]
        context = torch.sum(lstm_output * weights.unsqueeze(-1), dim=1)  # [B, H]
        return context

class DeepBiLSTMFusionModel(nn.Module):
    def __init__(self, num_classes=11):
        super(DeepBiLSTMFusionModel, self).__init__()

        # Pose CNN Branch
        self.pose_net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # Output: [B, 256, 1, 1]
        )

        # IMU BiLSTM + Attention
        # self.imu_lstm = nn.LSTM(input_size=18, hidden_size=64, num_layers=2,
        #                         batch_first=True, dropout=0.3, bidirectional=True)

        self.imu_lstm = nn.LSTM(input_size=24, hidden_size=64, num_layers=2,
                                batch_first=True, dropout=0.3, bidirectional=True)
        self.attention = Attention(hidden_dim=128)  # BiLSTM output dim = 64*2

        # Fusion
        self.fc1 = nn.Linear(256 + 128, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)




    def forward(self, pose, imu):
        # Pose is already [B, 3, 150, 16]
        x_pose = self.pose_net(pose).squeeze(-1).squeeze(-1)  # [B, 256]

        # IMU: [B, 250, 24] → BiLSTM + Attention
        x_imu, _ = self.imu_lstm(imu)   # [B, T, 128]
        x_imu = self.attention(x_imu)   # [B, 128]

        # Fusion
        x = torch.cat((x_pose, x_imu), dim=1)  # [B, 384]
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

    # def forward(self, pose, imu):
    #     # Pose: [B, 150, 18, 3] → [B, 3, 150, 18]
    #     x_pose = pose.permute(0, 3, 1, 2)
    #     x_pose = self.pose_net(x_pose).squeeze(-1).squeeze(-1)  # [B, 256]

    #     # IMU: [B, 250, 18] → BiLSTM + Attention
    #     x_imu, _ = self.imu_lstm(imu)   # [B, T, 128]
    #     x_imu = self.attention(x_imu)   # [B, 128]

    #     # Fusion
    #     x = torch.cat((x_pose, x_imu), dim=1)  # [B, 384]
    #     x = F.relu(self.fc1(x))
    #     x = self.dropout(x)
    #     return self.fc2(x)



# ----------------------------------------------

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class Attention(nn.Module):
#     def __init__(self, hidden_dim):
#         super(Attention, self).__init__()
#         self.attn = nn.Linear(hidden_dim, 1)

#     def forward(self, lstm_output):
#         # lstm_output: [B, T, H]
#         weights = self.attn(lstm_output).squeeze(-1)  # [B, T]
#         weights = F.softmax(weights, dim=1)           # [B, T]
#         context = torch.sum(lstm_output * weights.unsqueeze(-1), dim=1)  # [B, H]
#         return context

# class DeepBiLSTMFusionModel(nn.Module):
#     def __init__(self, num_classes=11):
#         super(DeepBiLSTMFusionModel, self).__init__()

#         # Pose CNN Branch
#         self.pose_net = nn.Sequential(
#             nn.Conv2d(3, 64, kernel_size=3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(),
#             nn.Conv2d(64, 128, kernel_size=3, padding=1),
#             nn.BatchNorm2d(128),
#             nn.ReLU(),
#             nn.Conv2d(128, 256, kernel_size=3, padding=1),
#             nn.BatchNorm2d(256),
#             nn.ReLU(),
#             nn.AdaptiveAvgPool2d((1, 1))  # Output: [B, 256, 1, 1]
#         )

#         # IMU BiLSTM + Attention
#         self.imu_lstm = nn.LSTM(
#             input_size=24,
#             hidden_size=64,
#             num_layers=2,
#             batch_first=True,
#             dropout=0.3,
#             bidirectional=True
#         )
#         self.attention = Attention(hidden_dim=128)  # BiLSTM output dim = 64*2
#         self.imu_norm = nn.LayerNorm(128)           # NEW: normalize IMU features

#         # Fusion
#         self.fc1 = nn.Linear(256 + 128, 256)
#         self.dropout = nn.Dropout(0.3)              # adjusted dropout
#         self.fc2 = nn.Linear(256, num_classes)

#     def forward(self, pose, imu):
#         # Pose branch: [B, 3, 150, 16]
#         x_pose = self.pose_net(pose).squeeze(-1).squeeze(-1)  # [B, 256]

#         # IMU branch: [B, 250, 24] → BiLSTM + Attention + LayerNorm
#         x_imu, _ = self.imu_lstm(imu)   # [B, T, 128]
#         x_imu = self.attention(x_imu)   # [B, 128]
#         x_imu = self.imu_norm(x_imu)    # stabilize

#         # Fusion
#         x = torch.cat((x_pose, x_imu), dim=1)  # [B, 384]
#         x = F.relu(self.fc1(x))
#         x = self.dropout(x)
#         return self.fc2(x)