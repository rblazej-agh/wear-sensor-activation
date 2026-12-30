import torch
import torch.nn as nn


class TinierHAR(nn.Module):
    def __init__(self, num_channels, num_classes, hidden=32, dropout=0.1):
        super().__init__()
        self.rnn = nn.GRU(num_channels, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        h, _ = self.rnn(x.transpose(1, 2))
        h = self.drop(h[:, -1, :])
        return self.fc(h)


class TinyHAR(nn.Module):
    def __init__(self, num_channels, num_classes, conv_ch=32, hidden=64, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_channels, conv_ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_ch),
            nn.ReLU(),
        )
        self.rnn = nn.GRU(conv_ch, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        z = self.conv(x).transpose(1, 2)
        h, _ = self.rnn(z)
        feat = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=1)
        return self.fc(self.drop(feat))
