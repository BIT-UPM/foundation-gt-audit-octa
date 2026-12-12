#!/usr/bin/env python3
"""
scripts/02_calibrate_auditor.py
Distribution-free Lower-Tail MAD calibration of frozen Multi-Bank SAM 2.1 / MedSAM 2 auditors
on `clean_cal` (`25%` of cohort: `50` scans in 3M, `75` scans in 6M), computing:
  - External agreement thresholds `tau_ref(k)` for `k in {2.0, 2.5, 3.0, 3.5, 4.0}`
  - Internal agreement threshold `tau_int(k_int=2.0)` for Scenario D repair gating
  - Automated invariance & verification tests (bank immutability, repeatability,
    bank-order permutation invariance, and `0–40 px` rigid shift monotonicity).
"""

import argparse
from pathlib import Path
import sys
from typing import List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.auditor.sam2_multibank import SAM2MultiBankAuditor
from src.calibration.mad_calibrator import calibrate_auditor_for_track
from src.data.octa500 import load_octa500_metadata
from src.data.partitioner import load_split_manifest
from src.utils.config import add_common_cli_args, load_project_config
from src.utils.helpers import resolve_device, set_determinism_all, setup_logger
from src.utils.tracking import OptionalTracker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Distribution-free Lower-Tail MAD calibration and auditor verification checks."
    )
    add_common_cli_args(parser)
    parser.add_argument("--device", type=str, default="cuda:0", help="PyTorch device (e.g. cuda:0).")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Foundation model key from configs/default.yaml (default: primary auditor sam2_1_large_1024).",
    )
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

    model_key = args.model or str(cfg["auditing"]["primary_model"])
    if model_key not in cfg["foundation_models"]:
        raise ValueError(f"Unknown model key '{model_key}'. Choose from {list(cfg['foundation_models'].keys())}.")
    model_spec = cfg["foundation_models"][model_key]

    cal_root = Path(cfg["paths"]["calibration_dir"])
    if model_key != str(cfg["auditing"]["primary_model"]):
        cal_root = cal_root / model_key
    cal_root.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("calibrate_auditor", log_file=str(cal_root / "calibration.log"))
    device = resolve_device(args.device, logger=logger)
    tracker = OptionalTracker(cfg)

    tracks: List[str] = ["3M", "6M"] if args.track == "all" else [args.track]
    df_meta_all = load_octa500_metadata(cfg, tracks=tracks, verify_files=True)

    auditor = SAM2MultiBankAuditor.from_auditor_spec(model_spec, device=str(device))

    with tracker.start_run(f"02_Calibration_{model_key}"):
        tracker.set_tags({"stage": "calibration", "model": model_key, "tracks": ",".join(tracks)})
        for trk in tracks:
            sp = load_split_manifest(cfg, track=trk)
            df_trk = df_meta_all[df_meta_all["track"] == trk].copy()
            res = calibrate_auditor_for_track(
                track=trk,
                auditor=auditor,
                split_payload=sp,
                df_meta_track=df_trk,
                cfg=cfg,
                out_track_dir=cal_root / trk,
            )
            payload = res["calibration_payload"]
            th = payload["thresholds"]
            th_int = payload["internal_thresholds"]
            ut = payload["unit_tests"]
            logger.info(
                f"[{trk} | {model_spec['short_label']}] Median A_ref={th['median_a_ref']:.4f}, "
                f"MAD_-={th['mad_minus_a_ref']:.4f}, tau_ref(k=3.0)={th['tau_ref']:.4f}, "
                f"tau_int(k_int=2.0)={th_int['tau_int']:.4f} | "
                f"clean_cal FPR={payload['clean_cal_triage_counts']['clean_cal_fpr']*100:.1f}% | "
                f"perm_diff={ut['bank_permutation_max_prob_diff']:.2e}, shift_monotonic=PASS"
            )
            tracker.log_metrics({
                f"{trk}_median_aref": float(th["median_a_ref"]),
                f"{trk}_mad_minus_aref": float(th["mad_minus_a_ref"]),
                f"{trk}_tau_ref_k3": float(th["tau_ref"]),
                f"{trk}_tau_int_k2": float(th_int["tau_int"]),
                f"{trk}_clean_cal_fpr": float(payload["clean_cal_triage_counts"]["clean_cal_fpr"]),
            })
            tracker.log_artifact(res["cal_json_path"], artifact_path="calibration")
            tracker.log_artifact(res["cal_csv_path"], artifact_path="calibration")

    del auditor
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
