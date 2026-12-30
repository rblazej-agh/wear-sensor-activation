import torch
import torch.nn as nn


class TinyTransformer(nn.Module):
    def __init__(self, num_channels, num_classes, patch=8, d_model=64, nhead=4, layers=2, dim_ff=128, dropout=0.1, max_patches=4096):
        super().__init__()
        self.patch = patch
        self.embed = nn.Conv1d(num_channels, d_model, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, max_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_ff, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        z = self.embed(x).transpose(1, 2)
        z = z + self.pos[:, : z.shape[1], :]
        z = self.encoder(z)
        return self.fc(self.drop(z.mean(dim=1)))
