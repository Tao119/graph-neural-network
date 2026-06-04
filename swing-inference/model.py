import torch
import torch.nn as nn
from config import NUM_PHASES, NUM_OUTPUTS


class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DSConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ViewEncoder(nn.Module):
    def __init__(self, num_phases=NUM_PHASES, out_dim=512):
        super().__init__()
        in_ch = num_phases * 3

        self.stem = ConvBnRelu(in_ch, 32, stride=2)
        self.blocks = nn.Sequential(
            DSConv(32,  64,  stride=1),
            DSConv(64,  128, stride=2),
            DSConv(128, 128, stride=1),
            DSConv(128, 256, stride=2),
            DSConv(256, 256, stride=1),
            DSConv(256, 512, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = out_dim

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T * C, H, W)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return x


class SwingNet(nn.Module):
    def __init__(self, num_outputs=NUM_OUTPUTS, dropout=0.3):
        super().__init__()
        self.front_enc = ViewEncoder()
        self.side_enc  = ViewEncoder()

        feat_dim = self.front_enc.out_dim + self.side_enc.out_dim

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_outputs),
        )

    def forward(self, front, side):
        f = self.front_enc(front) if front is not None else torch.zeros(
            side.shape[0], self.front_enc.out_dim, device=side.device)
        s = self.side_enc(side) if side is not None else torch.zeros(
            front.shape[0], self.side_enc.out_dim, device=front.device)
        return self.head(torch.cat([f, s], dim=1))
