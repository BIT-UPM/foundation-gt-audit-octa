"""
src/training/optimizer.py
SGD + Nesterov momentum and Polynomial LR scheduler (`(1 - epoch / max_epochs)^0.9`).
"""

from typing import Any, Dict, Tuple

import torch
from torch.optim.lr_scheduler import _LRScheduler


class PolyLRScheduler(_LRScheduler):
    """Polynomial learning rate decay matching nnU-Net v2."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_epochs: int = 50,
        exponent: float = 0.9,
        last_epoch: int = -1,
    ):
        self.max_epochs = max(1, int(max_epochs))
        self.exponent = float(exponent)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        progress = min(max(float(self.last_epoch) / float(self.max_epochs), 0.0), 0.999999)
        coeff = (1.0 - progress) ** self.exponent
        return [base_lr * coeff for base_lr in self.base_lrs]


def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    config: Dict[str, Any],
) -> Tuple[torch.optim.Optimizer, _LRScheduler]:
    tr_cfg = config.get("training", {})
    opt_name = str(tr_cfg.get("optimizer", "SGD")).upper()
    lr = float(tr_cfg.get("initial_lr", 0.01))
    wd = float(tr_cfg.get("weight_decay", 3e-5))
    num_epochs = int(tr_cfg.get("num_epochs", 50))

    params = [p for p in model.parameters() if p.requires_grad]
    if opt_name == "SGD":
        optimizer = torch.optim.SGD(
            params,
            lr=lr,
            momentum=float(tr_cfg.get("momentum", 0.99)),
            nesterov=bool(tr_cfg.get("nesterov", True)),
            weight_decay=wd,
        )
    elif opt_name == "ADAMW":
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    else:
        raise ValueError(f"Unsupported optimizer '{opt_name}'.")

    scheduler = PolyLRScheduler(
        optimizer=optimizer,
        max_epochs=num_epochs,
        exponent=float(tr_cfg.get("poly_exponent", 0.9)),
    )
    return optimizer, scheduler
