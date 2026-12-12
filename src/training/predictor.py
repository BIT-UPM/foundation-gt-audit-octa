"""
src/training/predictor.py
Native-grid 4-pass flip Test-Time Augmentation (TTA) inference engine.
Predicts probabilities on `[384, 384]`, averages across 4 flip views, resamples
bilinearly to each scan's native FoV grid (`304x304` for 3M, `400x400` for 6M),
thresholds at `>= 0.5`, and computes standardized FAZ metrics.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.metrics.faz_metrics import compute_clinical_faz_metrics
from src.utils.helpers import resolve_amp_dtype


def unwrap_compiled_model(model: nn.Module) -> nn.Module:
    return model._orig_mod if hasattr(model, "_orig_mod") else model


class NativeGridPredictor:
    """Evaluates segmentation models on native FoV resolution with optional 4-pass flip TTA."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        tta: bool = True,
        use_amp: bool = True,
        amp_dtype_str: str = "bfloat16",
    ):
        self.model = unwrap_compiled_model(model).to(device)
        self.model.eval()
        self.device = device
        self.tta = bool(tta)
        self.use_amp = bool(use_amp) and (device.type == "cuda")
        self.amp_dtype = resolve_amp_dtype(amp_dtype_str)

    @torch.inference_mode()
    def predict_native_prob_and_mask(
        self,
        image_tensor: torch.Tensor,
        native_hw: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        x = image_tensor.to(self.device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
            p1 = F.softmax(self.model(x).float(), dim=1)
            if self.tta:
                p2 = torch.flip(F.softmax(self.model(torch.flip(x, dims=[2])).float(), dim=1), dims=[2])
                p3 = torch.flip(F.softmax(self.model(torch.flip(x, dims=[3])).float(), dim=1), dims=[3])
                p4 = torch.flip(F.softmax(self.model(torch.flip(x, dims=[2, 3])).float(), dim=1), dims=[2, 3])
                probs_net = 0.25 * (p1 + p2 + p3 + p4)
            else:
                probs_net = p1

        if probs_net.shape[-2:] != tuple(native_hw):
            probs_nat = F.interpolate(
                probs_net,
                size=tuple(native_hw),
                mode="bilinear",
                align_corners=False,
            )
        else:
            probs_nat = probs_net

        fg_prob = probs_nat[0, 1].cpu().numpy().astype(np.float32)
        bin_mask = (fg_prob >= 0.5).astype(np.uint8)
        return fg_prob, bin_mask

    @torch.inference_mode()
    def evaluate_loader(
        self,
        loader: DataLoader,
        save_masks_dir: Optional[str] = None,
        save_probs_dir: Optional[str] = None,
    ) -> pd.DataFrame:
        if save_masks_dir:
            os.makedirs(save_masks_dir, exist_ok=True)
        if save_probs_dir:
            os.makedirs(save_probs_dir, exist_ok=True)

        rows: List[Dict[str, Any]] = []
        for batch in loader:
            img = batch["image"]
            native_gt = batch["native_gt"][0]
            native_hw = batch["native_hw"][0]
            sid = int(batch["subject_id"][0])
            track = str(batch["track"][0])
            fov = str(batch["fov"][0])
            disease = str(batch["disease"][0])
            stratum = str(batch["clinical_stratum"][0])
            fold = int(batch["fold"][0]) if "fold" in batch else -1

            fg_prob, pred_bin = self.predict_native_prob_and_mask(img, native_hw=native_hw)

            if save_masks_dir:
                Image.fromarray((pred_bin * 255).astype(np.uint8)).save(
                    os.path.join(save_masks_dir, f"{sid}.png")
                )
            if save_probs_dir:
                np.save(os.path.join(save_probs_dir, f"{sid}.npy"), fg_prob.astype(np.float16))

            clin = compute_clinical_faz_metrics(pred_mask=pred_bin, gt_mask=native_gt, fov=track)
            rows.append({
                "subject_id": sid,
                "track": track,
                "fov": fov,
                "fold": fold,
                "disease": disease,
                "clinical_stratum": stratum,
                **clin,
            })

        return pd.DataFrame(rows)
