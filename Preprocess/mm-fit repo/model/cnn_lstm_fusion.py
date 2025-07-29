
import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNEncoder(nn.Module):
    def __init__(self, input_channels=3, output_dim=128):
        super(CNNEncoder, self).__init__()
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output_dim = output_dim
        self.fc = nn.Linear(128, output_dim)

    def forward(self, x):
        # x shape: (batch_size, channels, time_steps)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)
        x = self.fc(x)
        return x  # (batch_size, output_dim)

class LSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2):
        super(LSTMEncoder, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.output_dim = hidden_dim

    def forward(self, x):
        # x shape: (batch_size, time_steps, features)
        _, (hn, _) = self.lstm(x)
        return hn[-1]  # (batch_size, hidden_dim)

class CNNLSTMClassifier(nn.Module):
    def __init__(self, pose_input_channels, sensor_input_dim, num_classes):
        super(CNNLSTMClassifier, self).__init__()
        self.cnn_encoder = CNNEncoder(input_channels=pose_input_channels)
        self.lstm_encoder = LSTMEncoder(input_dim=sensor_input_dim)
        self.fc1 = nn.Linear(self.cnn_encoder.output_dim + self.lstm_encoder.output_dim, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, pose_seq, sensor_seq):
        # pose_seq: (batch_size, channels, time_steps)
        # sensor_seq: (batch_size, time_steps, features)
        pose_feat = self.cnn_encoder(pose_seq)
        sensor_feat = self.lstm_encoder(sensor_seq)
        fused = torch.cat((pose_feat, sensor_feat), dim=1)
        x = F.relu(self.fc1(fused))
        x = self.dropout(x)
        return self.fc2(x)
