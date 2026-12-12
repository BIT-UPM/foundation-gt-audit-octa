"""
src/training/trainer.py
Modular PyTorch segmentation trainer with `bfloat16`/`float16` AMP, optional `torch.compile`,
gradient clipping, periodic native-grid validation, and optional tracking.
"""

import os
import tempfile
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.metrics.faz_metrics import compute_binary_dsc
from src.training.predictor import unwrap_compiled_model
from src.utils.helpers import resolve_amp_dtype, setup_logger
from src.utils.tracking import OptionalTracker


class SegmentationTrainer:
    """Trains a 2D segmentation network with PolyLR, AMP, and native-grid validation."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        config: Dict[str, Any],
        device: torch.device,
        output_dir: str,
        logger_name: str = "trainer",
        tracker: Optional[OptionalTracker] = None,
        val_every_n_epochs: int = 5,
    ):
        self.raw_model = model.to(device)
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.output_dir = output_dir
        self.tracker = tracker
        self.val_every_n_epochs = max(1, int(val_every_n_epochs))

        os.makedirs(self.output_dir, exist_ok=True)
        self.logger = setup_logger(logger_name, log_file=os.path.join(self.output_dir, "train.log"))

        tr_cfg = config.get("training", {})
        self.num_epochs = int(tr_cfg.get("num_epochs", 50))
        self.use_amp = bool(tr_cfg.get("amp", True)) and (device.type == "cuda")
        self.amp_dtype_str = str(tr_cfg.get("amp_dtype", "bfloat16"))
        self.amp_dtype = resolve_amp_dtype(self.amp_dtype_str)
        self.use_scaler = self.use_amp and (self.amp_dtype == torch.float16)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)
        self.grad_clip = float(tr_cfg.get("grad_clip_norm", 12.0))

        self.is_compiled = False
        if bool(tr_cfg.get("compile", False)) and device.type == "cuda":
            dev_tag = f"cuda{device.index if device.index is not None else 0}"
            inductor_dir = os.path.join(tempfile.gettempdir(), f"torchinductor_gt_audit_{dev_tag}")
            os.makedirs(inductor_dir, exist_ok=True)
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
            self.model = torch.compile(self.raw_model)
            self.is_compiled = True
        else:
            self.model = self.raw_model

        self.history: List[Dict[str, float]] = []
        self.best_val_dsc = -1.0
        self.best_epoch = -1

    def _train_one_epoch(self) -> float:
        self.model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in self.train_loader:
            images = batch["image"].to(self.device, non_blocking=True)
            if "label_ds" in batch:
                targets = [t.to(self.device, non_blocking=True) for t in batch["label_ds"]]
            else:
                targets = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)

            if self.use_scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.grad_clip)
                self.optimizer.step()

            running_loss += float(loss.detach().item())
            n_batches += 1

        return running_loss / max(1, n_batches)

    @torch.inference_mode()
    def _validate_native_dsc(self) -> float:
        if self.val_loader is None:
            return float("nan")
        eval_mod = unwrap_compiled_model(self.model)
        eval_mod.eval()
        dscs: List[float] = []
        for batch in self.val_loader:
            x = batch["image"].to(self.device, non_blocking=True)
            nat_gt = batch["native_gt"][0]
            nat_hw = batch["native_hw"][0]
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                logits = eval_mod(x).float()
                probs = F.softmax(logits, dim=1)
            if probs.shape[-2:] != tuple(nat_hw):
                probs = F.interpolate(probs, size=tuple(nat_hw), mode="bilinear", align_corners=False)
            pred_bin = (probs[0, 1].cpu().numpy() >= 0.5).astype("uint8")
            dscs.append(compute_binary_dsc(pred_bin, nat_gt, empty_value=0.0))
        return float(sum(dscs) / max(1, len(dscs)))

    def fit(self, save_best_checkpoint: bool = False) -> Dict[str, Any]:
        t0 = time.time()
        self.logger.info(
            f"Starting training: epochs={self.num_epochs}, device={self.device}, "
            f"amp={self.amp_dtype_str}, compiled={self.is_compiled}"
        )

        for epoch in range(self.num_epochs):
            ep_t0 = time.time()
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            train_loss = self._train_one_epoch()
            self.scheduler.step()

            do_val = (
                self.val_loader is not None
                and ((epoch + 1) % self.val_every_n_epochs == 0 or (epoch + 1) == self.num_epochs or epoch == 0)
            )
            val_dsc = self._validate_native_dsc() if do_val else float("nan")
            ep_sec = time.time() - ep_t0

            row: Dict[str, float] = {
                "epoch": float(epoch + 1),
                "lr": current_lr,
                "train_loss": train_loss,
                "epoch_sec": ep_sec,
            }
            if do_val:
                row["val_native_dsc"] = val_dsc
                if val_dsc > self.best_val_dsc:
                    self.best_val_dsc = val_dsc
                    self.best_epoch = epoch + 1
                    if save_best_checkpoint:
                        torch.save(
                            {"epoch": epoch + 1, "state_dict": unwrap_compiled_model(self.model).state_dict()},
                            os.path.join(self.output_dir, "checkpoint_best.pth"),
                        )

            self.history.append(row)

            if self.tracker is not None and self.tracker.enabled:
                ml_metrics = {"train_loss": train_loss, "lr": current_lr, "epoch_sec": ep_sec}
                if do_val:
                    ml_metrics["val_native_dsc"] = val_dsc
                self.tracker.log_metrics(ml_metrics, step=epoch + 1)

            if do_val or (epoch + 1) % 10 == 0:
                val_str = f"{val_dsc:.4f}" if do_val else "-"
                self.logger.info(
                    f"Epoch [{epoch + 1:03d}/{self.num_epochs:03d}] "
                    f"loss={train_loss:.4f} | lr={current_lr:.6f} | val_dsc={val_str} | {ep_sec:.1f}s"
                )

        final_ckpt_path = os.path.join(self.output_dir, "checkpoint_final.pth")
        torch.save(
            {
                "epoch": self.num_epochs,
                "best_val_dsc": self.best_val_dsc,
                "state_dict": unwrap_compiled_model(self.model).state_dict(),
            },
            final_ckpt_path,
        )

        hist_csv = os.path.join(self.output_dir, "training_history.csv")
        pd.DataFrame(self.history).to_csv(hist_csv, index=False)

        total_sec = time.time() - t0
        self.logger.info(
            f"Finished {self.num_epochs} epochs in {total_sec:.1f}s | "
            f"final_loss={self.history[-1]['train_loss']:.4f} | best_val_dsc={self.best_val_dsc:.4f}"
        )
        return {
            "final_checkpoint": final_ckpt_path,
            "history_csv": hist_csv,
            "final_train_loss": float(self.history[-1]["train_loss"]),
            "final_val_dsc": float(self.history[-1].get("val_native_dsc", float("nan"))),
            "best_val_dsc": float(self.best_val_dsc),
            "total_train_sec": float(total_sec),
        }
