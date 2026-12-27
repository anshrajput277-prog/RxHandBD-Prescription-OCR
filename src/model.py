"""CRNN-CTC recogniser matching RxHandBD paper Section IV-B (~2.23M params)."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CRNN(nn.Module):
    """Six 3x3 Conv-BN-ReLU blocks (32,64,96,96,160,160) -> 2x48 feature map ->
    2-layer BiLSTM (192 per direction, dropout 0.25) -> Linear -> CTC logits.

    Input shape:  (B, 1, 48, 192)
    Output shape: (T=48, B, num_classes) log-probabilities (ready for nn.CTCLoss)
    """

    def __init__(self, num_classes: int, in_channels: int = 1, hidden_size: int = 192, dropout: float = 0.25):
        super().__init__()
        self.cnn = nn.Sequential(
            # (1, 48, 192) -> (32, 24, 96)
            ConvBNReLU(in_channels, 32),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            # (32, 24, 96) -> (64, 12, 48)
            ConvBNReLU(32, 64),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            # (64, 12, 48) -> (96, 6, 48)
            ConvBNReLU(64, 96),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # (96, 6, 48) -> (96, 3, 48)
            ConvBNReLU(96, 96),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # (96, 3, 48) -> (160, 3, 48)
            ConvBNReLU(96, 160),
            # (160, 3, 48) -> (160, 2, 48)
            ConvBNReLU(160, 160),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(1, 1)),
        )
        # 2 rows * 160 channels = 320-dim vectors across 48 timesteps
        self.rnn = nn.LSTM(
            input_size=320,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=dropout,
            batch_first=False,
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)  # (B, 160, 2, 48)
        b, c, h, w = feat.shape
        if h != 2:
            raise ValueError(f"Expected CNN output height=2, got {h} (full shape {feat.shape})")
        # Concatenate the two rows into 320-dim vector per column timestep
        seq = feat.permute(3, 0, 2, 1).contiguous().view(w, b, h * c)  # (T=48, B, 320)
        rnn_out, _ = self.rnn(seq)  # (T=48, B, 384)
        logits = self.fc(rnn_out)  # (T=48, B, num_classes)
        return torch.log_softmax(logits, dim=-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = CRNN(num_classes=69)
    x = torch.randn(4, 1, 48, 192)
    y = m(x)
    print(f"Output shape: {tuple(y.shape)}, Trainable params: {count_parameters(m):,} ({count_parameters(m)/1e6:.2f}M)")
