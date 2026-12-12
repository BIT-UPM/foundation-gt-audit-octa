#!/usr/bin/env python3
"""
scripts/01_oof_and_partition.py
5-fold stratified 2D U-Net out-of-fold (OOF) training and zero-leakage cohort partitioning.

Modes:
  - Default: Trains 5-fold stratified 2D U-Net models on OCTA-3M and/or OCTA-6M, evaluates
    OOF composite reference agreement (`A_ref = 0.5 * DSC + 0.5 * NSD_tau`), and writes
    zero-leakage split manifests to `outputs/splits/splits_{3M,6M}.json`.
  - `--use-locked-splits`: Copies and verifies the bundled locked split manifests from
    `manifests/splits_{3M,6M}.json` directly into `outputs/splits/` without retraining OOF models.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import build_seg_dataloaders
from src.data.octa500 import load_octa500_metadata
from src.data.partitioner import (
    assign_oof_cv_folds,
    construct_zero_leakage_splits,
    save_split_manifest,
    verify_split_integrity,
)
from src.models.unet2d import build_criterion, build_unet2d
from src.training.optimizer import build_optimizer_and_scheduler
from src.training.predictor import NativeGridPredictor
from src.training.trainer import SegmentationTrainer
from src.utils.config import add_common_cli_args, load_project_config
from src.utils.helpers import resolve_device, set_determinism_all, setup_logger
from src.utils.tracking import OptionalTracker


def _rows_to_items(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return [
        {
            "subject_id": int(r["subject_id"]),
            "track": str(r["track"]),
            "fov": str(r["fov"]),
            "disease": str(r["disease"]),
            "clinical_stratum": str(r["clinical_stratum"]),
            "fold": int(r["fold"]),
            "image": str(r["image_path"]),
            "label": str(r["mask_path"]),
            "label_is_encoded": False,
        }
        for _, r in df.iterrows()
    ]


def run_oof_and_partition(
    cfg: Dict[str, Any],
    tracks: List[str],
    device_str: str,
    use_locked_splits: bool = False,
) -> None:
    seed = int(cfg["experiment"].get("seed", 42))
    set_determinism_all(seed)

    oof_root = Path(cfg["paths"]["oof_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)
    oof_root.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("oof_and_partition", log_file=str(oof_root / "oof_and_partition.log"))

    if use_locked_splits:
        for trk in tracks:
            src_json = manifests_dir / f"splits_{trk}.json"
            if not src_json.exists():
                raise FileNotFoundError(f"Bundled split manifest not found: {src_json}")
            with open(src_json, "r", encoding="utf-8") as f:
                sp = json.load(f)
            verify_split_integrity(sp, track_cfg=cfg["dataset"]["tracks"][trk])
            dst_json = splits_dir / f"splits_{trk}.json"
            shutil.copy2(src_json, dst_json)
            logger.info(f"[{trk}] Verified and copied locked split manifest -> {dst_json} ({sp['counts']})")
        return

    device = resolve_device(device_str, logger=logger)
    tracker = OptionalTracker(cfg)
    df_meta_all = load_octa500_metadata(cfg, tracks=tracks, verify_files=True)
    n_folds = int(cfg["partitioning"].get("oof_num_folds", 5))

    with tracker.start_run("01_OOF_and_Partition"):
        tracker.set_tags({"stage": "oof_and_partition", "tracks": ",".join(tracks)})
        for trk in tracks:
            trk_dir = oof_root / trk
            trk_dir.mkdir(parents=True, exist_ok=True)
            df_trk = df_meta_all[df_meta_all["track"] == trk].copy()
            df_cv = assign_oof_cv_folds(df_trk, n_splits=n_folds, seed=seed)
            df_cv.to_csv(trk_dir / f"cv_5fold_assignment_{trk}.csv", index=False)

            oof_parts: List[pd.DataFrame] = []
            fold_summaries: List[Dict[str, Any]] = []
            oof_masks_dir = trk_dir / "oof_masks"
            oof_masks_dir.mkdir(parents=True, exist_ok=True)

            for fold_idx in range(n_folds):
                fold_seed = seed + (300 if trk == "3M" else 600) + fold_idx
                set_determinism_all(fold_seed)

                df_tr = df_cv[df_cv["fold"] != fold_idx].reset_index(drop=True)
                df_va = df_cv[df_cv["fold"] == fold_idx].reset_index(drop=True)
                train_loader, val_loader = build_seg_dataloaders(
                    train_items=_rows_to_items(df_tr),
                    val_items=_rows_to_items(df_va),
                    config=cfg,
                    seed=fold_seed,
                )
                assert val_loader is not None

                model = build_unet2d(cfg)
                criterion = build_criterion(cfg)
                optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
                fold_dir = trk_dir / f"fold_{fold_idx}"

                trainer = SegmentationTrainer(
                    model=model,
                    criterion=criterion,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    config=cfg,
                    device=device,
                    output_dir=str(fold_dir),
                    logger_name=f"oof_{trk}_f{fold_idx}",
                    tracker=None,
                    val_every_n_epochs=5,
                )
                fit_info = trainer.fit(save_best_checkpoint=False)

                predictor = NativeGridPredictor(
                    model=trainer.raw_model,
                    device=device,
                    tta=bool(cfg.get("inference", {}).get("tta", True)),
                    use_amp=bool(cfg["training"].get("amp", True)),
                    amp_dtype_str=str(cfg["training"].get("amp_dtype", "bfloat16")),
                )
                df_fold_oof = predictor.evaluate_loader(
                    loader=val_loader,
                    save_masks_dir=str(oof_masks_dir),
                    save_probs_dir=None,
                )
                oof_parts.append(df_fold_oof)
                fold_summaries.append({
                    "track": trk,
                    "fold": fold_idx,
                    "n_train": int(len(df_tr)),
                    "n_val": int(len(df_va)),
                    "oof_mean_aref": round(float(df_fold_oof["a_ref"].mean()), 5),
                    "oof_mean_dsc": round(float(df_fold_oof["dsc"].mean()), 5),
                    "oof_mean_nsd": round(float(df_fold_oof["nsd"].mean()), 5),
                    "final_train_loss": round(float(fit_info["final_train_loss"]), 6),
                    "total_train_sec": round(float(fit_info["total_train_sec"]), 2),
                })

            df_oof = pd.concat(oof_parts, ignore_index=True).sort_values("subject_id").reset_index(drop=True)
            df_oof.to_csv(trk_dir / f"oof_predictions_{trk}.csv", index=False)
            with open(trk_dir / f"fold_summaries_{trk}.json", "w", encoding="utf-8") as f:
                json.dump(fold_summaries, f, indent=2)

            split_payload = construct_zero_leakage_splits(df_oof=df_oof, track=trk, config=cfg, seed=seed)
            out_sp = splits_dir / f"splits_{trk}.json"
            save_split_manifest(split_payload, str(out_sp))

            logger.info(
                f"[{trk}] OOF mean A_ref={df_oof['a_ref'].mean():.4f} "
                f"(DSC={df_oof['dsc'].mean():.4f}, NSD={df_oof['nsd'].mean():.4f}) | "
                f"Saved verified splits -> {out_sp}"
            )
            tracker.log_metrics({
                f"{trk}_oof_aref": float(df_oof["a_ref"].mean()),
                f"{trk}_oof_dsc": float(df_oof["dsc"].mean()),
                f"{trk}_oof_nsd": float(df_oof["nsd"].mean()),
            })
            tracker.log_artifact(str(out_sp), artifact_path="splits")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="5-fold stratified 2D U-Net OOF training and zero-leakage cohort partitioning."
    )
    add_common_cli_args(parser)
    parser.add_argument("--device", type=str, default="cuda:0", help="PyTorch device (e.g. cuda:0 or cpu).")
    parser.add_argument(
        "--use-locked-splits",
        action="store_true",
        help="Skip OOF retraining and verify/copy the bundled locked splits from manifests/.",
    )
    args = parser.parse_args()

    cfg = load_project_config(
        config_path=args.config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        manifests_dir=args.manifests_dir,
        enable_mlflow=args.mlflow,
        include_unet_config=(not args.use_locked_splits),
    )
    tracks = ["3M", "6M"] if args.track == "all" else [args.track]
    run_oof_and_partition(cfg=cfg, tracks=tracks, device_str=args.device, use_locked_splits=args.use_locked_splits)


if __name__ == "__main__":
    main()
