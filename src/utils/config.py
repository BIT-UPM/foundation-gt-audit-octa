"""
src/utils/config.py
Portable configuration loading, relative path resolution, and standardized CLI argument helpers.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.helpers import deep_merge_dicts, load_yaml_config


REPO_ROOT = Path(__file__).resolve().parents[2]


def add_common_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Adds standard portable path, device, and optional tracking flags to a CLI parser."""
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "default.yaml"),
        help="Path to the main YAML configuration file (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to the OCTA-500 dataset root (overrides paths.data_dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for experiment outputs (overrides paths.output_dir).",
    )
    parser.add_argument(
        "--manifests-dir",
        type=str,
        default=None,
        help="Directory containing bundled split/corruption manifests (overrides paths.manifests_dir).",
    )
    parser.add_argument(
        "--track",
        type=str,
        default="all",
        choices=["all", "3M", "6M"],
        help="OCTA-500 field-of-view track to run (3M, 6M, or all).",
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Enable optional MLflow run and artifact tracking (disabled by default).",
    )
    return parser


def _resolve_path(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p).resolve()


def load_project_config(
    config_path: str,
    data_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    manifests_dir: Optional[str] = None,
    enable_mlflow: Optional[bool] = None,
    include_unet_config: bool = False,
) -> Dict[str, Any]:
    """
    Loads `default.yaml`, optionally merges `unet2d.yaml`, applies CLI overrides,
    and resolves portable relative paths against the repository root.
    """
    cfg = load_yaml_config(config_path)

    if include_unet_config:
        unet_ref = cfg.get("downstream_ablation", {}).get("unet_config", "unet2d.yaml")
        cfg_dir = Path(config_path).resolve().parent
        unet_path = Path(unet_ref) if Path(unet_ref).is_absolute() else (cfg_dir / unet_ref)
        unet_cfg = load_yaml_config(str(unet_path))
        cfg = deep_merge_dicts(unet_cfg, cfg)

    paths = cfg.setdefault("paths", {})
    if data_dir is not None:
        paths["data_dir"] = data_dir
    if output_dir is not None:
        paths["output_dir"] = output_dir
    if manifests_dir is not None:
        paths["manifests_dir"] = manifests_dir

    data_root = _resolve_path(str(paths.get("data_dir", "data/OCTA-500")), REPO_ROOT)
    out_root = _resolve_path(str(paths.get("output_dir", "outputs")), REPO_ROOT)
    man_root = _resolve_path(str(paths.get("manifests_dir", "manifests")), REPO_ROOT)

    paths["data_dir"] = str(data_root)
    paths["output_dir"] = str(out_root)
    paths["manifests_dir"] = str(man_root)
    paths["oof_dir"] = str(out_root / "oof_partition")
    paths["splits_dir"] = str(out_root / "splits")
    paths["calibration_dir"] = str(out_root / "calibration")
    paths["corruptions_dir"] = str(out_root / "corruptions")
    paths["flagging_dir"] = str(out_root / "audit_flagging")
    paths["ablation_dir"] = str(out_root / "downstream_ablation")
    paths["optimal_k_dir"] = str(out_root / "downstream_ablation" / "optimal_k")
    paths["factorial_dir"] = str(out_root / "foundation_factorial")
    paths["trainpool_zeroshot_dir"] = str(out_root / "trainpool_zeroshot")

    ml_cfg = cfg.setdefault("mlflow", {})
    if enable_mlflow:
        ml_cfg["enabled"] = True

    return cfg
