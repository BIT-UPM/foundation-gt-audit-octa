"""
src/data/transforms.py
MONAI-based 2D preprocessing and data augmentation pipeline inspired by nnU-Net v2.
Loads native OCTA-500 `.bmp` images (`304x304` or `400x400`) and FAZ masks, resizes network
inputs to `384x384` (`bilinear` for images, `nearest-exact` for masks), applies per-image
z-score normalization, and generates multi-scale deep supervision targets.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from monai.transforms import (
    CastToTyped,
    Compose,
    EnsureTyped,
    MapTransform,
    RandAdjustContrastd,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandRotated,
    RandScaleIntensityd,
    RandScaleIntensityFixedMeand,
    RandSimulateLowResolutiond,
    RandZoomd,
)


class LoadAndPreprocessOCTAd(MapTransform):
    """
    Deterministic transform (cached in RAM by MONAI `CacheDataset`):
      1. Loads grayscale superficial OCTA `.bmp` scan as float32 `(1, H_nat, W_nat)`.
      2. Loads binary FAZ mask (`(arr > 0) -> {0, 1}`, or preserves `{0, 1, 255}` if `label_is_encoded`).
      3. Preserves native-grid binary GT mask in `native_gt` `(H_nat, W_nat)` uint8.
      4. Resizes `image` (`bilinear`) and `label` (`nearest-exact`) to `input_size` (`384x384`).
      5. Applies per-image z-score normalization.
    """

    def __init__(self, keys: List[str], input_size: Tuple[int, int] = (384, 384)):
        super().__init__(keys)
        self.input_size = (int(input_size[0]), int(input_size[1]))

    @staticmethod
    def _read_2d(src: Any) -> np.ndarray:
        if isinstance(src, (str, os.PathLike)):
            arr = np.array(Image.open(src))
        else:
            arr = np.asarray(src)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return arr

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        img_np = self._read_2d(d["image"]).astype(np.float32)
        native_h, native_w = int(img_np.shape[0]), int(img_np.shape[1])
        d["native_hw"] = (native_h, native_w)

        lbl_raw = self._read_2d(d["label"])
        if bool(d.get("label_is_encoded", False)):
            lbl_enc = lbl_raw.astype(np.int64)
            native_gt = (lbl_enc == 1).astype(np.uint8)
        else:
            native_gt = (lbl_raw > 0).astype(np.uint8)
            lbl_enc = native_gt.astype(np.int64)

        if "clean_gt" in d and d["clean_gt"] is not None:
            clean_raw = self._read_2d(d["clean_gt"])
            d["native_gt"] = (clean_raw > 0).astype(np.uint8)
        else:
            d["native_gt"] = native_gt

        img_t = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)
        lbl_t = torch.from_numpy(lbl_enc).float().unsqueeze(0).unsqueeze(0)

        if (native_h, native_w) != self.input_size:
            img_t = F.interpolate(img_t, size=self.input_size, mode="bilinear", align_corners=False)
            lbl_t = F.interpolate(lbl_t, size=self.input_size, mode="nearest-exact")

        img_3d = img_t.squeeze(0)
        mean = img_3d.mean()
        std = img_3d.std()
        img_3d = (img_3d - mean) / torch.clamp(std, min=1e-8)

        d["image"] = img_3d.to(torch.float32)
        d["label"] = lbl_t.squeeze(0).to(torch.long)
        return d


class DownsampleGroundTruthForDSd(MapTransform):
    """Creates multi-scale deep-supervision target masks (`label_ds`) via `nearest-exact`."""

    def __init__(self, keys: List[str], scales: List[float], output_key: str = "label_ds"):
        super().__init__(keys)
        self.scales = list(scales)
        self.output_key = output_key

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.keys:
            lbl = torch.as_tensor(d[key])
            lbl_2d = lbl.squeeze(0) if (lbl.ndim == 3 and lbl.shape[0] == 1) else lbl
            orig_h, orig_w = int(lbl_2d.shape[-2]), int(lbl_2d.shape[-1])
            lbl_4d = lbl_2d.unsqueeze(0).unsqueeze(0).float()

            ds_list: List[torch.Tensor] = []
            for s in self.scales:
                if abs(s - 1.0) < 1e-8:
                    ds_list.append(lbl_2d.long())
                else:
                    th = max(1, int(round(orig_h * s)))
                    tw = max(1, int(round(orig_w * s)))
                    down = F.interpolate(lbl_4d, size=(th, tw), mode="nearest-exact").squeeze(0).squeeze(0).long()
                    ds_list.append(down)
            d[self.output_key] = ds_list
        return d


def get_training_transforms(
    input_size: Tuple[int, int] = (384, 384),
    deep_supervision_scales: Optional[List[float]] = None,
    aug_config: Optional[Dict[str, Any]] = None,
) -> Compose:
    """Constructs cached deterministic loader + stochastic nnU-Net v2 2D augmentations."""
    aug = aug_config or {}
    rot_prob = float(aug.get("rotation_prob", 0.2))
    rot_range = float(aug.get("rotation_range_rad", np.pi))
    scale_prob = float(aug.get("scale_prob", 0.2))
    scale_range = tuple(aug.get("scale_range", (0.7, 1.4)))
    noise_prob = float(aug.get("gaussian_noise_prob", 0.1))
    noise_var = tuple(aug.get("gaussian_noise_var", (0.0, 0.1)))
    blur_prob = float(aug.get("gaussian_blur_prob", 0.1))
    blur_sigma = tuple(aug.get("gaussian_blur_sigma", (0.5, 1.0)))
    bright_prob = float(aug.get("brightness_prob", 0.15))
    bright_range = tuple(aug.get("brightness_range", (0.75, 1.25)))
    contrast_prob = float(aug.get("contrast_prob", 0.15))
    contrast_range = tuple(aug.get("contrast_range", (-0.25, 0.25)))
    low_res_prob = float(aug.get("low_res_prob", 0.125))
    low_res_scale = tuple(aug.get("low_res_scale", (0.5, 1.0)))
    gamma_inv_prob = float(aug.get("gamma_inv_prob", 0.1))
    gamma_inv_range = tuple(aug.get("gamma_inv_range", (0.7, 1.5)))
    gamma_prob = float(aug.get("gamma_prob", 0.3))
    gamma_range = tuple(aug.get("gamma_range", (0.7, 1.5)))
    mirror_prob = float(aug.get("mirror_prob", 0.5))

    bright_factor = (bright_range[0] - 1.0, bright_range[1] - 1.0)

    steps: List[Any] = [
        LoadAndPreprocessOCTAd(keys=["image", "label"], input_size=input_size),
        EnsureTyped(keys=["image", "label"], track_meta=False),
        RandRotated(
            keys=["image", "label"],
            range_x=rot_range,
            mode=["bilinear", "nearest"],
            prob=rot_prob,
            padding_mode="zeros",
        ),
        RandZoomd(
            keys=["image", "label"],
            min_zoom=scale_range[0],
            max_zoom=scale_range[1],
            mode=["bilinear", "nearest"],
            prob=scale_prob,
            padding_mode="constant",
        ),
        RandGaussianNoised(
            keys=["image"],
            prob=noise_prob,
            mean=0.0,
            std=float(np.sqrt(noise_var[1])),
        ),
        RandGaussianSmoothd(
            keys=["image"],
            prob=blur_prob,
            sigma_x=blur_sigma,
            sigma_y=blur_sigma,
            approx="erf",
        ),
        RandScaleIntensityd(keys=["image"], factors=bright_factor, prob=bright_prob),
        RandScaleIntensityFixedMeand(
            keys=["image"],
            factors=contrast_range,
            preserve_range=True,
            prob=contrast_prob,
        ),
        RandSimulateLowResolutiond(
            keys=["image"],
            prob=low_res_prob,
            zoom_range=low_res_scale,
            downsample_mode="nearest",
            upsample_mode="bilinear",
        ),
    ]
    if gamma_inv_prob > 0.0:
        steps.append(
            RandAdjustContrastd(
                keys=["image"],
                gamma=gamma_inv_range,
                prob=gamma_inv_prob,
                invert_image=True,
                retain_stats=True,
            )
        )
    steps.extend([
        RandAdjustContrastd(
            keys=["image"],
            gamma=gamma_range,
            prob=gamma_prob,
            invert_image=False,
            retain_stats=True,
        ),
        RandFlipd(keys=["image", "label"], spatial_axis=0, prob=mirror_prob),
        RandFlipd(keys=["image", "label"], spatial_axis=1, prob=mirror_prob),
        CastToTyped(keys=["image", "label"], dtype=[torch.float32, torch.long]),
    ])

    if deep_supervision_scales:
        steps.append(
            DownsampleGroundTruthForDSd(keys=["label"], scales=deep_supervision_scales, output_key="label_ds")
        )

    return Compose(steps)


def get_validation_transforms(input_size: Tuple[int, int] = (384, 384)) -> Compose:
    """Deterministic validation/inference transform pipeline."""
    return Compose([
        LoadAndPreprocessOCTAd(keys=["image", "label"], input_size=input_size),
        EnsureTyped(keys=["image", "label"], track_meta=False),
        CastToTyped(keys=["image", "label"], dtype=[torch.float32, torch.long]),
    ])
