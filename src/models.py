"""
Models:
- build_model: U-Net (segmentation_models_pytorch) with an ImageNet encoder, 1-channel stem and a
  classification head on the encoder bottleneck (image-level "class present" logits) -> (seg_logits, cls_logits);
  arch="unet_scse" adds scSE attention to the decoder blocks (v17)
- arch_of_weights: the architecture ("unet" / "unet_scse") a saved state dict belongs to
- ModelEMA: exponential moving average of the weights (used for validation and inference)
- ScratchUNet: the 4-stage U-Net built from native PyTorch layers (Milestone 1 / Kaggle v2 baseline)
"""
import torch
import torch.nn as nn

from src.config import CLASS_NAMES


ARCHS = ("unet", "unet_scse")


def build_model(encoder="resnet34", weights="imagenet", n_classes=len(CLASS_NAMES), arch="unet"):
    import segmentation_models_pytorch as smp
    if arch not in ARCHS:
        raise ValueError(f"unknown architecture {arch}")
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=1, classes=n_classes,
                    decoder_attention_type="scse" if arch == "unet_scse" else None,
                    aux_params={"classes": n_classes, "pooling": "avg", "dropout": 0.3})


def arch_of_weights(state_dict, encoder="resnet34"):
    """Architecture whose parameters match state_dict exactly (plain and scSE U-Nets have different keys)."""
    for arch in ARCHS:
        try:
            build_model(encoder, weights=None, arch=arch).load_state_dict(state_dict)
            return arch
        except RuntimeError:
            continue
    raise ValueError("the weights match neither a U-Net nor an scSE U-Net with this encoder")


class ModelEMA:
    """Keeps `self.module` as an exponential moving average of `model`'s weights (buffers are copied)."""
    def __init__(self, model, module, decay=0.998):
        self.module = module
        self.module.load_state_dict(model.state_dict())
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.step = 0

    @torch.no_grad()
    def update(self, model):
        decay = min(self.decay, (1 + self.step) / (10 + self.step))
        for e, p in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(decay).add_(p.detach(), alpha=1 - decay)
            else:
                e.copy_(p)
        self.step += 1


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
    """Custom U-Net built from scratch for 1-channel input and 4 defect classes (segmentation logits only)."""
    def __init__(self, in_channels=1, num_classes=len(CLASS_NAMES), base_filters=32):
        super().__init__()
        f = base_filters
        self.enc1 = DoubleConvBlock(in_channels, f)
        self.enc2 = DoubleConvBlock(f, f * 2)
        self.enc3 = DoubleConvBlock(f * 2, f * 4)
        self.enc4 = DoubleConvBlock(f * 4, f * 8)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConvBlock(f * 8, f * 16)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec4 = DoubleConvBlock(f * 16 + f * 8, f * 8)
        self.dec3 = DoubleConvBlock(f * 8 + f * 4, f * 4)
        self.dec2 = DoubleConvBlock(f * 4 + f * 2, f * 2)
        self.dec1 = DoubleConvBlock(f * 2 + f, f)
        self.head = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return self.head(d1)
