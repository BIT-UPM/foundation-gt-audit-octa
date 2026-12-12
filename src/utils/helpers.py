"""
src/utils/helpers.py
Deterministic seeding, YAML configuration merging, GPU device verification, and logging utilities.
"""

from copy import deepcopy
import logging
import os
import random
import sys
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logger(
    name: str = "foundation-gt-audit",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configures a root-propagating logger with single-stream console output and optional file logging."""
    root = logging.getLogger()
    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATEFMT)
    console_streams = {sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__}
    has_console = any(
        isinstance(h, logging.StreamHandler)
        and not isinstance(h, logging.FileHandler)
        and getattr(h, "stream", None) in console_streams
        for h in root.handlers
    )
    if not has_console:
        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(formatter)
        root.addHandler(ch)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = True

    if log_file:
        norm_path = os.path.abspath(log_file)
        os.makedirs(os.path.dirname(norm_path), exist_ok=True)
        has_file = any(
            isinstance(h, logging.FileHandler) and os.path.abspath(h.baseFilename) == norm_path
            for h in root.handlers
        )
        if not has_file:
            fh = logging.FileHandler(norm_path, mode="a", encoding="utf-8")
            fh.setLevel(level)
            fh.setFormatter(formatter)
            root.addHandler(fh)

    return logger


def set_determinism_all(seed: int = 42, soft_cudnn_benchmark: bool = False) -> None:
    """Sets deterministic random seeds across Python, NumPy, PyTorch, CUDA, and MONAI."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    try:
        from monai.utils import set_determinism

        set_determinism(seed=seed)
    except ImportError:
        pass

    if soft_cudnn_benchmark:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merges `override` into a deep copy of `base`."""
    merged = deepcopy(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = deep_merge_dicts(merged[k], v)
        else:
            merged[k] = deepcopy(v)
    return merged


def load_yaml_config(config_path: str, base_config_path: Optional[str] = None) -> Dict[str, Any]:
    """Loads a YAML configuration file and optionally merges it atop `_base_` or `base_config_path`."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    resolved_base = base_config_path
    if resolved_base is None and "_base_" in cfg:
        base_ref = str(cfg["_base_"])
        resolved_base = (
            base_ref
            if os.path.isabs(base_ref)
            else os.path.join(os.path.dirname(os.path.abspath(config_path)), base_ref)
        )

    if resolved_base is not None and os.path.abspath(resolved_base) != os.path.abspath(config_path):
        base_cfg = load_yaml_config(resolved_base)
        cfg = deep_merge_dicts(base_cfg, cfg)
        cfg.pop("_base_", None)
    return cfg


def resolve_device(device_str: Optional[str] = None, logger: Optional[logging.Logger] = None) -> torch.device:
    """Resolves a PyTorch device and logs GPU properties when CUDA is active."""
    if not device_str:
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"

    if device_str.startswith("cuda") and not torch.cuda.is_available():
        if logger:
            logger.warning(f"Requested {device_str} but CUDA is unavailable; falling back to CPU.")
        return torch.device("cpu")

    device = torch.device(device_str)
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        if logger:
            logger.info(f"Resolved PyTorch device cuda:{idx} -> {props.name} ({vram_gb:.1f} GiB VRAM)")
    return device


def resolve_amp_dtype(dtype_str: str = "bfloat16") -> torch.dtype:
    """Maps string AMP dtype ('bfloat16' or 'float16') to torch.dtype."""
    norm = str(dtype_str).strip().lower()
    if norm in ("bf16", "bfloat16"):
        return torch.bfloat16
    if norm in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"Unsupported amp_dtype '{dtype_str}'. Expected 'bfloat16' or 'float16'.")
