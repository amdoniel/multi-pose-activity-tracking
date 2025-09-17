#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
imu_lstm_model.py – IMU-only BiLSTM baseline
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class IMULSTMModel(nn.Module):
    def __init__(self, input_size=24, hidden_size=64, num_layers=2, num_classes=11, dropout=0.3):
        """
        IMU-only baseline:
          - input_size: 8 modalities × 3 axes = 24 features
          - BiLSTM → Attention pooling → Classifier
        """
        super(IMULSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout,
                            bidirectional=True)
        self.fc1 = nn.Linear(hidden_size * 2, 128)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, imu):
        # imu: [B, T, 24]
        x, _ = self.lstm(imu)           # [B, T, H*2]
        x = torch.mean(x, dim=1)        # average pooling across time
        x = F.relu(self.fc1(x))         # [B, 128]
        x = self.dropout(x)
        return self.fc2(x)              # [B, num_classes]
