"""
SegClsLoss = positive-weighted pixel BCE + soft Dice on POSITIVE (image, class) pairs only + weighted image-level BCE.

Computing Dice only where the class is present avoids the collapse seen in Kaggle v6, where a soft Dice averaged
over all pairs (84% empty) rewarded predicting "empty" everywhere.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SegClsLoss(nn.Module):
    def __init__(self, pos_weights, cls_weight=0.5, smooth=1.0):
        super().__init__()
        self.register_buffer("pos_weights", torch.tensor(pos_weights, dtype=torch.float32).view(1, -1, 1, 1))
        self.cls_weight = cls_weight
        self.smooth = smooth

    def forward(self, seg_logits, cls_logits, masks, labels):
        seg_logits, cls_logits = seg_logits.float(), cls_logits.float()
        bce = F.binary_cross_entropy_with_logits(seg_logits, masks, pos_weight=self.pos_weights)
        probs, t = torch.sigmoid(seg_logits).flatten(2), masks.flatten(2)
        pos = t.sum(-1) > 0
        if pos.any():
            inter = (probs * t).sum(-1)[pos]
            dice = (2 * inter + self.smooth) / (probs.sum(-1)[pos] + t.sum(-1)[pos] + self.smooth)
            dice_loss = 1 - dice.mean()
        else:
            dice_loss = seg_logits.sum() * 0
        cls = F.binary_cross_entropy_with_logits(cls_logits, labels)
        return bce + dice_loss + self.cls_weight * cls
