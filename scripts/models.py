"""
Segmentation Model Architectures & Custom Loss Functions:
- Model 1: ScratchUNet (4-stage Encoder-Decoder built from native PyTorch layers)
- BCEDiceLoss: Positive-weighted Binary Cross-Entropy + Soft Dice Loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ScratchUNet(nn.Module):
    """Custom U-Net built from scratch for 1-channel input and 4 defect classes."""
    def __init__(self, in_channels=1, num_classes=4, base_filters=32):
        super().__init__()
        f = base_filters
        self.enc1 = DoubleConvBlock(in_channels, f)
        self.enc2 = DoubleConvBlock(f, f * 2)
        self.enc3 = DoubleConvBlock(f * 2, f * 4)
        self.enc4 = DoubleConvBlock(f * 4, f * 8)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConvBlock(f * 8, f * 16)

        self.up4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec4 = DoubleConvBlock(f * 16 + f * 8, f * 8)
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = DoubleConvBlock(f * 8 + f * 4, f * 4)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = DoubleConvBlock(f * 4 + f * 2, f * 2)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = DoubleConvBlock(f * 2 + f, f)
        self.head = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class BCEDiceLoss(nn.Module):
    """Combined Positive-Weighted BCE and Soft Dice Loss."""
    def __init__(self, pos_weights=(2.0, 4.0, 1.2, 1.8), bce_weight=0.5, smooth=1e-6):
        super().__init__()
        self.register_buffer("pos_weights", torch.tensor(pos_weights, dtype=torch.float32).view(1, -1, 1, 1))
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weights)
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(probs.size(0), probs.size(1), -1)
        targets_flat = targets.view(targets.size(0), targets.size(1), -1)
        intersection = (probs_flat * targets_flat).sum(dim=2)
        dice = (2.0 * intersection + self.smooth) / (probs_flat.sum(dim=2) + targets_flat.sum(dim=2) + self.smooth)
        return self.bce_weight * bce + (1.0 - self.bce_weight) * (1.0 - dice.mean())
