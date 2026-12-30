import torch.nn as nn


class ConvCNN(nn.Module):
    def __init__(self, num_channels, num_classes, channels=(32, 64, 128), dropout=0.2):
        super().__init__()
        blocks = []
        c_in = num_channels
        for c in channels:
            blocks += [
                nn.Conv1d(c_in, c, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(c),
                nn.ReLU(),
            ]
            c_in = c
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x):
        z = self.blocks(x)
        z = z.mean(dim=2)
        return self.fc(self.drop(z))
