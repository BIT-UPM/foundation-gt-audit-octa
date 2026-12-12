"""
src/models/loss.py
Compound Soft Dice + Cross-Entropy loss with pixel-wise `ignore_index` support
and multi-scale Deep Supervision.
"""

from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Memory-efficient batch Soft Dice loss supporting optional pixel-wise `ignore_index`."""

    def __init__(
        self,
        smooth: float = 1e-5,
        batch_dice: bool = True,
        do_bg: bool = False,
        ignore_index: Optional[int] = 255,
    ):
        super().__init__()
        self.smooth = smooth
        self.batch_dice = batch_dice
        self.do_bg = do_bg
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == 4 and target.shape[1] == 1:
            target = target.squeeze(1)
        target = target.long()

        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        if self.ignore_index is not None:
            valid_mask = (target != self.ignore_index).unsqueeze(1).float()
            safe_target = torch.where(target == self.ignore_index, torch.zeros_like(target), target)
        else:
            valid_mask = torch.ones((target.shape[0], 1, target.shape[1], target.shape[2]), device=logits.device)
            safe_target = target

        target_oh = F.one_hot(safe_target.clamp(0, num_classes - 1), num_classes=num_classes).permute(0, 3, 1, 2).float()
        probs = probs * valid_mask
        target_oh = target_oh * valid_mask

        if not self.do_bg and num_classes > 1:
            probs = probs[:, 1:]
            target_oh = target_oh[:, 1:]

        reduce_dims = (0, 2, 3) if self.batch_dice else (2, 3)
        intersect = torch.sum(probs * target_oh, dim=reduce_dims)
        sum_pred = torch.sum(probs, dim=reduce_dims)
        sum_gt = torch.sum(target_oh, dim=reduce_dims)

        dice = (2.0 * intersect + self.smooth) / (sum_pred + sum_gt + self.smooth)
        return 1.0 - dice.mean()


class DiceAndCELoss(nn.Module):
    """Combined Soft Dice + Cross-Entropy loss with optional pixel-wise `ignore_index`."""

    def __init__(
        self,
        weight_ce: float = 1.0,
        weight_dice: float = 1.0,
        batch_dice: bool = True,
        smooth: float = 1e-5,
        do_bg: bool = False,
        ignore_index: Optional[int] = 255,
    ):
        super().__init__()
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.ignore_index = ignore_index if ignore_index is not None else -100
        self.ce = nn.CrossEntropyLoss(ignore_index=self.ignore_index, reduction="none")
        self.dc = SoftDiceLoss(
            smooth=smooth,
            batch_dice=batch_dice,
            do_bg=do_bg,
            ignore_index=ignore_index,
        )

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == 4 and target.shape[1] == 1:
            target = target.squeeze(1)
        target = target.long()

        if self.weight_ce > 0:
            ce_map = self.ce(logits, target)
            valid = target != self.ignore_index
            ce_loss = ce_map[valid].mean() if valid.any() else logits.sum() * 0.0
        else:
            ce_loss = 0.0

        dc_loss = self.dc(logits, target) if self.weight_dice > 0 else 0.0
        return self.weight_ce * ce_loss + self.weight_dice * dc_loss


class DeepSupervisionLossWrapper(nn.Module):
    """Multi-scale deep supervision wrapper downsampling targets via `nearest-exact`."""

    def __init__(self, loss: nn.Module, weights: List[float]):
        super().__init__()
        self.loss = loss
        self.weights = list(weights)

    def forward(
        self,
        outputs: Union[torch.Tensor, List[torch.Tensor]],
        target: Union[torch.Tensor, List[torch.Tensor]],
    ) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            tgt = target[0] if isinstance(target, list) else target
            return self.loss(outputs, tgt)

        total = outputs[0].sum() * 0.0
        for idx, out_s in enumerate(outputs):
            if idx >= len(self.weights) or self.weights[idx] <= 0.0:
                continue
            if isinstance(target, list):
                tgt_s = target[idx]
            else:
                tgt_4d = target.unsqueeze(1).float() if target.ndim == 3 else target.float()
                if tgt_4d.shape[-2:] != out_s.shape[-2:]:
                    tgt_s = F.interpolate(tgt_4d, size=out_s.shape[-2:], mode="nearest-exact").squeeze(1).long()
                else:
                    tgt_s = tgt_4d.squeeze(1).long()
            total = total + self.weights[idx] * self.loss(out_s, tgt_s)
        return total
