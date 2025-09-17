# # pose_cnn_model.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class PoseCNNModel(nn.Module):
#     def __init__(self, num_classes=11):
#         super(PoseCNNModel, self).__init__()

#         # CNN branch (same as fusion's pose branch)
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
#             nn.AdaptiveAvgPool2d((1, 1))  # -> [B, 256, 1, 1]
#         )

#         # Classifier head
#         self.fc1 = nn.Linear(256, 128)
#         self.dropout = nn.Dropout(0.5)
#         self.fc2 = nn.Linear(128, num_classes)

#     def forward(self, pose):
#         # pose: [B, 3, 150, 16]
#         x_pose = self.pose_net(pose).squeeze(-1).squeeze(-1)  # -> [B, 256]
#         x = F.relu(self.fc1(x_pose))
#         x = self.dropout(x)
#         return self.fc2(x)



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
pose_cnn_model.py – Pose-only CNN baseline for MM-Fit
- Takes 3D pose sequences (3 coords × 150 frames × 16 joints)
- CNN encoder + classifier
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PoseCNNModel(nn.Module):
    def __init__(self, num_classes=11):
        super(PoseCNNModel, self).__init__()

        # CNN branch for pose [B, 3, 150, 16]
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
            nn.AdaptiveAvgPool2d((1, 1))  # → [B, 256, 1, 1]
        )

        # Classifier
        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, pose):
        """
        Args:
            pose: [B, 3, 150, 16] (channels × time × joints)
        Returns:
            logits: [B, num_classes]
        """
        x = self.pose_net(pose).squeeze(-1).squeeze(-1)  # [B, 256]
        x = F.relu(self.fc1(x))                          # [B, 128]
        x = self.dropout(x)
        logits = self.fc2(x)                             # [B, num_classes]
        return logits