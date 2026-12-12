"""
src/data/dataset.py
MONAI `CacheDataset` and iteration-based sampler for OCTA-500 FAZ segmentation training & evaluation.
"""

from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from monai.data import CacheDataset, Dataset

from src.data.transforms import get_training_transforms, get_validation_transforms


class IterationBasedSampler(Sampler):
    """Samples `iterations_per_epoch * batch_size` indices per epoch with replacement."""

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        iterations_per_epoch: int = 250,
        seed: int = 42,
    ):
        super().__init__()
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.iterations_per_epoch = int(iterations_per_epoch)
        self.total_samples = self.iterations_per_epoch * self.batch_size
        self.generator = torch.Generator()
        self.generator.manual_seed(int(seed))

    def __iter__(self) -> Iterator[int]:
        indices = torch.randint(
            low=0,
            high=self.dataset_size,
            size=(self.total_samples,),
            generator=self.generator,
        ).tolist()
        return iter(indices)

    def __len__(self) -> int:
        return self.total_samples


def _unwrap_plain_tensor(t: torch.Tensor) -> torch.Tensor:
    """Strips MONAI `MetaTensor` wrapper into a zero-copy plain `torch.Tensor` for `torch.compile`."""
    if hasattr(t, "as_tensor"):
        return t.as_tensor()
    if type(t) is not torch.Tensor:
        return t.as_subclass(torch.Tensor)
    return t


def octa_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Stacks network tensors as plain `torch.Tensor` while keeping native-resolution GT masks."""
    out: Dict[str, Any] = {
        "image": torch.stack([_unwrap_plain_tensor(b["image"]) for b in batch], dim=0),
        "label": torch.stack([_unwrap_plain_tensor(b["label"]) for b in batch], dim=0),
        "native_gt": [np.asarray(b["native_gt"], dtype=np.uint8) for b in batch],
        "native_hw": [tuple(b["native_hw"]) for b in batch],
    }
    for meta_key in ("subject_id", "track", "fov", "disease", "clinical_stratum", "fold"):
        if meta_key in batch[0]:
            out[meta_key] = [b[meta_key] for b in batch]

    if "label_ds" in batch[0]:
        n_scales = len(batch[0]["label_ds"])
        out["label_ds"] = [
            torch.stack([_unwrap_plain_tensor(b["label_ds"][s]) for b in batch], dim=0)
            for s in range(n_scales)
        ]
    return out


def build_seg_dataloaders(
    train_items: List[Dict[str, Any]],
    val_items: Optional[List[Dict[str, Any]]],
    config: Dict[str, Any],
    seed: int = 42,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Builds cached training and validation DataLoaders from item dictionaries."""
    data_cfg = config["data"]
    net_cfg = config.get("network", {})
    aug_cfg = config.get("augmentation", {})

    input_size = tuple(data_cfg.get("input_size", [384, 384]))
    batch_size = int(data_cfg.get("batch_size", 16))
    num_workers = int(data_cfg.get("num_workers", 4))
    cache_rate = float(data_cfg.get("cache_rate", 1.0))
    iters_per_epoch = int(data_cfg.get("iterations_per_epoch", 250))

    ds_scales = (
        net_cfg.get("deep_supervision_scales", [1.0, 0.5, 0.25, 0.125, 0.0625])
        if bool(net_cfg.get("deep_supervision", True))
        else None
    )

    tr_tf = get_training_transforms(
        input_size=input_size,
        deep_supervision_scales=ds_scales,
        aug_config=aug_cfg,
    )
    if cache_rate > 0.0:
        train_ds = CacheDataset(
            data=train_items, transform=tr_tf, cache_rate=cache_rate, num_workers=num_workers, progress=False
        )
    else:
        train_ds = Dataset(data=train_items, transform=tr_tf)

    sampler = IterationBasedSampler(
        dataset_size=len(train_ds),
        batch_size=batch_size,
        iterations_per_epoch=iters_per_epoch,
        seed=seed,
    )

    def _worker_init(worker_id: int) -> None:
        w_seed = (seed + worker_id) % (2**31)
        np.random.seed(w_seed)
        torch.manual_seed(w_seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=octa_collate_fn,
        worker_init_fn=_worker_init,
        persistent_workers=(num_workers > 0),
    )

    val_loader: Optional[DataLoader] = None
    if val_items is not None and len(val_items) > 0:
        val_tf = get_validation_transforms(input_size=input_size)
        if cache_rate > 0.0:
            val_ds = CacheDataset(
                data=val_items,
                transform=val_tf,
                cache_rate=cache_rate,
                num_workers=max(1, num_workers // 2),
                progress=False,
            )
        else:
            val_ds = Dataset(data=val_items, transform=val_tf)
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=max(1, num_workers // 2),
            pin_memory=True,
            collate_fn=octa_collate_fn,
        )

    return train_loader, val_loader
