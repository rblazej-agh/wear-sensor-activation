import torch.nn as nn


class LSTMClassifier(nn.Module):
    def __init__(self, num_channels, num_classes, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.rnn = nn.LSTM(num_channels, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        h, _ = self.rnn(x.transpose(1, 2))
        return self.fc(self.drop(h[:, -1, :]))
