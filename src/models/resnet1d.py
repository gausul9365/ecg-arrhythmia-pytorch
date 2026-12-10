
import torch
import torch.nn as nn


class ResidualBlock1D(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        kernel_size=3,
        stride=1,
        dropout=0.2
    ):
        super().__init__()

        padding = kernel_size // 2

        # Main path: first convolution
        self.conv1 = nn.Conv1d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

        # Main path: second convolution
        self.conv2 = nn.Conv1d(
            in_channels=out_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_ch)

        # Skip path: project when shape changes
        if in_ch != out_ch or stride != 1:
            self.skip_connection = nn.Sequential(
                nn.Conv1d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm1d(out_ch)
            )
        else:
            self.skip_connection = nn.Identity()

    def forward(self, x):
        identity = self.skip_connection(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)

        return out


class ResNet1D(nn.Module):
    def __init__(self, num_classes=5, dropout=0.2):
        super().__init__()

        # Initial feature extraction: 1 channel -> 32 channels
        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels=1,
                out_channels=32,
                kernel_size=7,
                stride=1,
                padding=3,
                bias=False
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True)
        )

        # Four residual stages
        self.stage1 = ResidualBlock1D(
            32, 32, kernel_size=3, stride=1, dropout=dropout
        )

        self.stage2 = ResidualBlock1D(
            32, 64, kernel_size=3, stride=2, dropout=dropout
        )

        self.stage3 = ResidualBlock1D(
            64, 128, kernel_size=3, stride=2, dropout=dropout
        )

        self.stage4 = ResidualBlock1D(
            128, 256, kernel_size=3, stride=2, dropout=dropout
        )

        # Convert temporal features into one feature vector
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Five AAMI classes: N, S, V, F, Q
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        x = self.global_pool(x)
        x = torch.flatten(x, start_dim=1)

        x = self.classifier(x)

        return x
