"""xresnet1d: 1D ResNet with the "bag of tricks" (ResNet-D) changes used by fastai's xresnet,
as in Strodthoff et al. (2021) for PTB-XL.

- 3-conv stem instead of a single wide conv
- downsampling shortcut = AvgPool + 1x1 conv (no information-dropping strided 1x1 conv)
- zero-initialised last BatchNorm in each residual branch (blocks start as identity)
- concat(avg, max) pooling head
Input (B, 12, T) standardized signal; output (B, n_classes) logits.
"""
from __future__ import annotations

import torch
from torch import nn


def conv_bn(ni, nf, ks=5, stride=1, act=True, zero_bn=False):
    bn = nn.BatchNorm1d(nf)
    nn.init.constant_(bn.weight, 0.0 if zero_bn else 1.0)
    layers = [nn.Conv1d(ni, nf, ks, stride, padding=ks // 2, bias=False), bn]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    def __init__(self, ni, nf, stride=1, ks=5):
        super().__init__()
        self.convs = nn.Sequential(conv_bn(ni, nf, ks, stride),
                                   conv_bn(nf, nf, ks, 1, act=False, zero_bn=True))
        idp = []
        if stride > 1:
            idp.append(nn.AvgPool1d(stride, stride, ceil_mode=True))
        if ni != nf:
            idp.append(conv_bn(ni, nf, 1, 1, act=False))
        self.idpath = nn.Sequential(*idp)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.idpath(x))


class XResNet1d(nn.Module):
    def __init__(self, in_ch=12, n_classes=5, widths=(64, 128, 192, 256),
                 blocks=(2, 2, 2, 2), ks=5, stem=(32, 32, 64), head_hidden=128,
                 dropout=(0.25, 0.5)):
        super().__init__()
        s = [conv_bn(in_ch, stem[0], ks, 2)] + [conv_bn(a, b, ks) for a, b in zip(stem, stem[1:])]
        self.stem = nn.Sequential(*s, nn.MaxPool1d(3, 2, 1))
        layers, ni = [], stem[-1]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            for j in range(n):
                layers.append(ResBlock(ni, w, stride=2 if (j == 0 and i > 0) else 1, ks=ks))
                ni = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.BatchNorm1d(2 * ni), nn.Dropout(dropout[0]), nn.Linear(2 * ni, head_hidden),
            nn.ReLU(inplace=True), nn.BatchNorm1d(head_hidden), nn.Dropout(dropout[1]),
            nn.Linear(head_hidden, n_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def features(self, x):
        """Pooled penultimate representation (B, 2*width)."""
        h = self.body(self.stem(x))
        return torch.cat([h.mean(-1), h.amax(-1)], dim=1)

    def forward(self, x):
        return self.head(self.features(x))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
