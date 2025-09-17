#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
deep_lstm_model.py – IMU-only model for MM-Fit
- Processes 8 IMU modalities (24 channels) as time series
- Deep BiLSTM with attention → classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_output):
        # lstm_output: [B, T, H]
        weights = self.attn(lstm_output).squeeze(-1)    # [B, T]
        weights = F.softmax(weights, dim=1)             # [B, T]
        context = torch.sum(lstm_output * weights.unsqueeze(-1), dim=1)  # [B, H]
        return context


class DeepLSTMModel(nn.Module):
    def __init__(self, input_size=24, hidden_size=64, num_layers=2, num_classes=11):
        """
        Args:
            input_size: number of IMU features per timestep (8 modalities × 3 axes = 24)
            hidden_size: LSTM hidden dimension
            num_layers: number of stacked LSTM layers
            num_classes: number of activity classes
        """
        super(DeepLSTMModel, self).__init__()

        # BiLSTM branch
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )

        # Attention
        self.attention = Attention(hidden_dim=hidden_size * 2)  # BiLSTM → 2*hidden_size

        # Classification head
        self.fc1 = nn.Linear(hidden_size * 2, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, imu):
        """
        Args:
            imu: [B, T, 24]  (time series of IMU features)
        Returns:
            logits: [B, num_classes]
        """
        x, _ = self.lstm(imu)         # [B, T, 2*hidden_size]
        x = self.attention(x)         # [B, 2*hidden_size]
        x = F.relu(self.fc1(x))       # [B, 128]
        x = self.dropout(x)
        logits = self.fc2(x)          # [B, num_classes]
        return logits