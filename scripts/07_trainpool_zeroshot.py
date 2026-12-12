#!/usr/bin/env python3
"""
scripts/07_trainpool_zeroshot.py
Full unmodified `train_pool` zero-shot foundation (`SAM2.1-L@1024`, `SAM2.1-T@1024`,
`MedSAM2-T@512`) vs. supervised 5-fold 2D U-Net OOF comparison (Clean Pool vs. Natural Tail
and per-pathology stratification, matching Appendix D of the manuscript).
"""

import argparse
from pathlib import Path
import sys
from typing import Dict

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.octa500 import load_octa500_metadata
from src.data.partitioner import load_split_manifest
from src.evaluation.foundation_benchmark import evaluate_trainpool_zeroshot_vs_oof
from src.utils.config import add_common_cli_args, load_project_config
from src.utils.helpers import set_determinism_all, setup_logger
from src.utils.tracking import OptionalTracker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unmodified train_pool zero-shot foundation vs. supervised 2D U-Net OOF comparison."
    )
    add_common_cli_args(parser)
    args = parser.parse_args()

    cfg = load_project_config(
        config_path=args.config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        manifests_dir=args.manifests_dir,
        enable_mlflow=args.mlflow,
    )
    seed = int(cfg["experiment"].get("seed", 42))
    set_determinism_all(seed)

    out_dir = Path(cfg["paths"]["trainpool_zeroshot_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("trainpool_zeroshot", log_file=str(out_dir / "trainpool_zeroshot.log"))
    tracker = OptionalTracker(cfg)

    tracks = ["3M", "6M"] if args.track == "all" else [args.track]
    df_meta_all = load_octa500_metadata(cfg, tracks=tracks, verify_files=True)
    flagging_dir = Path(cfg["paths"]["flagging_dir"])
    oof_dir = Path(cfg["paths"]["oof_dir"])

    splits: Dict[str, dict] = {}
    oof_dfs: Dict[str, pd.DataFrame] = {}
    for trk in tracks:
        splits[trk] = load_split_manifest(cfg, track=trk)
        oof_csv = oof_dir / trk / f"oof_predictions_{trk}.csv"
        if oof_csv.exists():
            oof_dfs[trk] = pd.read_csv(oof_csv)
        else:
            logger.warning(
                f"[{trk}] Supervised OOF predictions not found at {oof_csv}; "
                "evaluating zero-shot foundation models only (run 01_oof_and_partition.py without "
                "--use-locked-splits to include supervised OOF rows)."
            )

    tables = evaluate_trainpool_zeroshot_vs_oof(
        cfg=cfg,
        splits=splits,
        df_meta_all=df_meta_all,
        flagging_dir=flagging_dir,
        oof_dfs=oof_dfs if oof_dfs else None,
        tracks=tracks,
        model_keys=list(cfg["trainpool_zeroshot"]["models"]),
    )

    csv_paths = {
        "per_scan": out_dir / "trainpool_zeroshot_per_scan.csv",
        "summary": out_dir / "trainpool_zeroshot_summary.csv",
        "wilcoxon": out_dir / "trainpool_zeroshot_wilcoxon.csv",
        "pathology": out_dir / "trainpool_zeroshot_pathology.csv",
    }
    for k, p in csv_paths.items():
        tables[k].to_csv(p, index=False)

    for _, row in tables["summary"].iterrows():
        logger.info(
            f"[{row['track']} | {row['model_label']}] n={int(row['n_train_pool'])} -> "
            f"A_ref={row['a_ref_mean']:.4f} (DSC={row['dsc_mean']:.4f}, NSD={row['nsd_mean']:.4f}) | "
            f"Clean={row['clean_a_ref_mean']:.4f}, Tail={row['tail_a_ref_mean']:.4f}"
        )

    with tracker.start_run("07_TrainPool_ZeroShot"):
        tracker.set_tags({"stage": "trainpool_zeroshot", "tracks": ",".join(tracks)})
        for p in csv_paths.values():
            tracker.log_artifact(str(p), artifact_path="tables")


if __name__ == "__main__":
    main()
