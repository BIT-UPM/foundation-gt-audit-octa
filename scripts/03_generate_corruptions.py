#!/usr/bin/env python3
"""
scripts/03_generate_corruptions.py
Generates deterministic, nested (`10% ⊂ 20% ⊂ 30%`) subtle 3-operator synthetic ground-truth
corruptions (`sector_morph`, `elastic_contour`, `spatial_shift`) bounded in `A_ref in [0.65, 0.80]`
strictly on clean non-tail training scans (`train_pool_clean`), leaving `natural_tail` unmodified.
"""

import argparse
from pathlib import Path
import sys
from typing import List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.corruptions.subtle_corruptor import generate_corruptions_for_track
from src.data.octa500 import load_octa500_metadata
from src.data.partitioner import load_split_manifest
from src.utils.config import add_common_cli_args, load_project_config
from src.utils.helpers import set_determinism_all, setup_logger
from src.utils.tracking import OptionalTracker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate nested subtle 3-operator synthetic GT corruptions on OCTA-500."
    )
    add_common_cli_args(parser)
    parser.add_argument(
        "--verify-bundled",
        action="store_true",
        help="Verify generated corrupted subject IDs and operators match manifests/corruptions_*.csv.",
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

    corr_dir = Path(cfg["paths"]["corruptions_dir"])
    corr_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("generate_corruptions", log_file=str(corr_dir / "corruptions.log"))
    tracker = OptionalTracker(cfg)

    tracks: List[str] = ["3M", "6M"] if args.track == "all" else [args.track]
    df_meta_all = load_octa500_metadata(cfg, tracks=tracks, verify_files=True)

    with tracker.start_run("03_Generate_Corruptions"):
        tracker.set_tags({"stage": "corruptions", "tracks": ",".join(tracks)})
        for trk in tracks:
            sp = load_split_manifest(cfg, track=trk)
            df_trk = df_meta_all[df_meta_all["track"] == trk].copy()
            res = generate_corruptions_for_track(
                track=trk,
                split_payload=sp,
                df_meta_track=df_trk,
                cfg=cfg,
                corruptions_dir=corr_dir,
            )
            summary = res["summary"]
            for r_key, r_info in summary["rates"].items():
                logger.info(
                    f"[{trk} {r_key}] corrupted={r_info['corrupted_count']}/{r_info['total']} "
                    f"(ops={r_info['operator_counts']}) | mean A_ref={r_info['aref_mean']:.4f} "
                    f"[{r_info['aref_min']:.4f}, {r_info['aref_max']:.4f}], DSC={r_info['dsc_mean']:.4f}, "
                    f"NSD={r_info['nsd_mean']:.4f}"
                )
                tracker.log_artifact(r_info["manifest_csv"], artifact_path="corruptions")

            if args.verify_bundled:
                man_dir = Path(cfg["paths"]["manifests_dir"])
                for rate in cfg["corruptions"]["noise_rates"]:
                    pct = int(round(float(rate) * 100))
                    ref_csv = man_dir / f"corruptions_{trk}_{pct}.csv"
                    if not ref_csv.exists():
                        raise FileNotFoundError(f"Bundled reference manifest missing: {ref_csv}")
                    df_ref = pd.read_csv(ref_csv).sort_values("subject_id").reset_index(drop=True)
                    df_gen = res["manifests_by_rate"][f"{pct}pct"].sort_values("subject_id").reset_index(drop=True)
                    assert (df_ref["subject_id"].to_numpy() == df_gen["subject_id"].to_numpy()).all()
                    assert (df_ref["is_corrupted"].to_numpy() == df_gen["is_corrupted"].to_numpy()).all()
                    assert (df_ref["corruption_operator"].to_numpy() == df_gen["corruption_operator"].to_numpy()).all()
                logger.info(f"[{trk}] Verified 100% parity with bundled manifests/corruptions_{trk}_*.csv.")


if __name__ == "__main__":
    main()
