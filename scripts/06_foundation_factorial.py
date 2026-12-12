#!/usr/bin/env python3
"""
scripts/06_foundation_factorial.py
Controlled 4-model zero-shot foundation factorial on untouched `clean_test`:
  1. `sam2_1_large_1024` (SAM2.1-L@1024)
  2. `sam2_1_tiny_1024`  (SAM2.1-T@1024 — isolates backbone capacity)
  3. `sam2_1_tiny_512`   (SAM2.1-T@512  — isolates input resolution)
  4. `medsam2_tiny_512`  (MedSAM2-T@512 — isolates medical fine-tuning)

Outputs zero-shot `clean_test` summary metrics (with latency and peak VRAM) and paired
two-sided Wilcoxon contrasts isolating scale, resolution, and medical domain fine-tuning.
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.octa500 import load_octa500_metadata
from src.data.partitioner import load_split_manifest
from src.evaluation.foundation_benchmark import (
    compute_clean_test_factorial_wilcoxon,
    evaluate_foundation_clean_test_on_track,
)
from src.utils.config import add_common_cli_args, load_project_config
from src.utils.helpers import resolve_device, set_determinism_all, setup_logger
from src.utils.tracking import OptionalTracker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled 4-model zero-shot foundation factorial on untouched clean_test."
    )
    add_common_cli_args(parser)
    parser.add_argument("--device", type=str, default="cuda:0", help="PyTorch device (e.g. cuda:0).")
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

    out_dir = Path(cfg["paths"]["factorial_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("foundation_factorial", log_file=str(out_dir / "foundation_factorial.log"))
    device = resolve_device(args.device, logger=logger)
    tracker = OptionalTracker(cfg)

    tracks = ["3M", "6M"] if args.track == "all" else [args.track]
    model_order = list(cfg["foundation_factorial"]["models"])
    models_cfg = cfg["foundation_models"]

    df_meta_all = load_octa500_metadata(cfg, tracks=tracks, verify_files=True)
    summary_rows: List[dict] = []
    clean_test_dfs: Dict[Tuple[str, str], pd.DataFrame] = {}

    for trk in tracks:
        sp = load_split_manifest(cfg, track=trk)
        df_trk = df_meta_all[df_meta_all["track"] == trk].copy()
        for mk in model_order:
            mspec = models_cfg[mk]
            res = evaluate_foundation_clean_test_on_track(
                track=trk,
                model_key=mk,
                model_spec=mspec,
                split_payload=sp,
                df_meta_track=df_trk,
                cfg=cfg,
                device=device,
                out_model_track_dir=out_dir / trk / mk,
                logger=logger,
            )
            summary_rows.append(res["summary"])
            clean_test_dfs[(trk, mk)] = res["clean_test_df"]

    df_summary = pd.DataFrame(summary_rows)
    df_wilcoxon = compute_clean_test_factorial_wilcoxon(clean_test_dfs, tracks=tracks)

    sum_csv = out_dir / "foundation_clean_test_summary.csv"
    wilc_csv = out_dir / "foundation_clean_test_wilcoxon.csv"
    df_summary.to_csv(sum_csv, index=False)
    df_wilcoxon.to_csv(wilc_csv, index=False)
    logger.info(f"Saved controlled 4-model factorial tables to {out_dir}")

    with tracker.start_run("06_Foundation_Factorial"):
        tracker.set_tags({"stage": "foundation_factorial", "models": ",".join(model_order), "tracks": ",".join(tracks)})
        tracker.log_artifact(str(sum_csv), artifact_path="tables")
        tracker.log_artifact(str(wilc_csv), artifact_path="tables")


if __name__ == "__main__":
    main()
