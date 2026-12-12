#!/usr/bin/env python3
"""
scripts/04_audit_flagging.py
Auxiliary-free multi-foundation ground-truth auditing and flagging benchmark across:
  - `SAM2.1-L@1024` (primary auditor)
  - `SAM2.1-T@1024`
  - `MedSAM2-T@512`
  - `MedSAM2-T@1024` (out-of-distribution resolution check)

Evaluates calibrated single-threshold binary triage (`A_ref < tau_ref(k)` across `k in {2.0..4.0}`),
continuous discrimination (`1 - A_ref` vs. `1 - DSC`), blind `natural_tail` discovery, and
cross-model flagging concordance, exporting portable CSV tables and cached consensus masks.
"""

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.auditor.sam2_multibank import CachedMemoryBank, SAM2MultiBankAuditor
from src.data.octa500 import load_octa500_metadata
from src.data.partitioner import load_split_manifest
from src.evaluation.detection import (
    compute_flagging_concordance,
    evaluate_binary_triage_for_rate,
    evaluate_detection_table_for_rate,
)
from src.metrics.faz_metrics import (
    calibrate_internal_aref_threshold,
    calibrate_single_aref_threshold,
    classify_binary_triage,
    compute_binary_dsc,
    compute_dual_axis_audit_metrics,
    get_default_nsd_tau_px,
)
from src.utils.config import add_common_cli_args, load_project_config
from src.utils.helpers import resolve_device, set_determinism_all, setup_logger
from src.utils.tracking import OptionalTracker


def _resolve_model_calibration(cfg: Dict[str, Any], out_dir: Path, track: str, model_key: str) -> Optional[Path]:
    cal_dir = Path(cfg["paths"]["calibration_dir"])
    cands = [
        cal_dir / model_key / f"calibration_{track}.json",
        out_dir / track / model_key / "calibration" / f"calibration_{track}.json",
    ]
    if model_key == str(cfg["auditing"]["primary_model"]):
        cands.insert(0, cal_dir / f"calibration_{track}.json")
    for p in cands:
        if p.exists():
            return p
    return None


def _calibrate_model_from_pool_cache(
    cfg: Dict[str, Any],
    track: str,
    model_key: str,
    model_spec: Dict[str, Any],
    split_payload: Dict[str, Any],
    meta_by_id: Dict[int, Any],
    pool_cache: Dict[int, Dict[str, Any]],
    eff_tau: float,
    cal_out_path: Path,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Calibrates `tau_ref(k)` and `tau_int(k_int)` on `clean_cal` directly from cached predictions."""
    cal_ids = [int(x) for x in split_payload["clean_cal"]]
    cal_rows: List[Dict[str, Any]] = []
    for sid in cal_ids:
        gt_bin = (np.array(Image.open(str(meta_by_id[sid]["mask_path"]))) > 0).astype(np.uint8)
        entry = pool_cache[sid]
        dual = compute_dual_axis_audit_metrics(
            gt_mask=gt_bin,
            bank_masks=entry["bank_masks"],
            bank_ious=entry["bank_ious"],
            fov=track,
            nsd_tau_px=eff_tau,
        )
        cal_rows.append({
            "subject_id": sid,
            "a_ref": float(dual["a_ref"]),
            "a_ext": float(dual["a_ext"]),
            "a_nsd": float(dual["a_nsd"]),
            "s_int": float(dual["s_int"]),
            "s_int_aref": float(dual["s_int_aref"]),
            "c_bar": float(dual["c_bar"]),
            "consensus_area_px": int(dual["consensus_area_px"]),
        })

    df_cal = pd.DataFrame(cal_rows)
    cal_cfg = cfg["calibration"]
    k_default = float(cal_cfg["k_default"])
    k_int = float(cal_cfg.get("k_internal", 2.0))
    fb_q = float(cal_cfg.get("fallback_quantile", 0.05))
    k_grid = [float(x) for x in cal_cfg.get("sensitivity_k_grid", [2.0, 2.5, 3.0, 3.5, 4.0])]

    locked_thresholds = calibrate_single_aref_threshold(
        a_ref_clean=df_cal["a_ref"].to_numpy(),
        a_dsc_clean=df_cal["a_ext"].to_numpy(),
        a_nsd_clean=df_cal["a_nsd"].to_numpy(),
        s_int_clean=df_cal["s_int"].to_numpy(),
        c_bar_clean=df_cal["c_bar"].to_numpy(),
        k=k_default,
        fallback_quantile=fb_q,
    )
    internal_thresholds = calibrate_internal_aref_threshold(
        s_int_aref_clean=df_cal["s_int_aref"].to_numpy(),
        k_int=k_int,
        fallback_quantile=fb_q,
    )

    sensitivity_grid: Dict[str, Dict[str, Any]] = {}
    for kv in k_grid:
        s_key = f"k_{kv:.1f}"
        th_k = calibrate_single_aref_threshold(
            a_ref_clean=df_cal["a_ref"].to_numpy(),
            a_dsc_clean=df_cal["a_ext"].to_numpy(),
            a_nsd_clean=df_cal["a_nsd"].to_numpy(),
            s_int_clean=df_cal["s_int"].to_numpy(),
            c_bar_clean=df_cal["c_bar"].to_numpy(),
            k=kv,
            fallback_quantile=fb_q,
        )
        n_flag_k = int(
            sum(
                classify_binary_triage(
                    float(r["a_ref"]), th_k["tau_ref"], consensus_nonempty=(int(r["consensus_area_px"]) > 0)
                )[0] == 1
                for _, r in df_cal.iterrows()
            )
        )
        th_k["clean_cal_flagged_count"] = n_flag_k
        th_k["clean_cal_fpr"] = round(float(n_flag_k / max(1, len(df_cal))), 5)
        sensitivity_grid[s_key] = th_k

    cal_payload = {
        "model_key": model_key,
        "short_label": str(model_spec["short_label"]),
        "track": track,
        "clean_cal_count": int(len(df_cal)),
        "thresholds": locked_thresholds,
        "internal_thresholds": internal_thresholds,
        "sensitivity_thresholds": sensitivity_grid,
    }
    cal_out_path.parent.mkdir(parents=True, exist_ok=True)
    df_cal.to_csv(cal_out_path.parent / f"clean_cal_metrics_{track}.csv", index=False)
    with open(cal_out_path, "w", encoding="utf-8") as f:
        json.dump(cal_payload, f, indent=2)
    logger.info(
        f"[{track} | {model_spec['short_label']}] Calibrated on clean_cal (n={len(df_cal)}): "
        f"Median A_ref={locked_thresholds['median_a_ref']:.4f}, MAD_-={locked_thresholds['mad_minus_a_ref']:.4f}, "
        f"tau_ref(k=3)={locked_thresholds['tau_ref']:.4f}, tau_int(k=2)={internal_thresholds['tau_int']:.4f}"
    )
    return cal_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auxiliary-free multi-foundation GT auditing and flagging benchmark."
    )
    add_common_cli_args(parser)
    parser.add_argument("--device", type=str, default="cuda:0", help="PyTorch device (e.g. cuda:0).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of foundation model keys to evaluate (default: all 4 flagging models).",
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

    out_dir = Path(cfg["paths"]["flagging_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("audit_flagging", log_file=str(out_dir / "audit_flagging.log"))
    device = resolve_device(args.device, logger=logger)
    tracker = OptionalTracker(cfg)

    tracks = ["3M", "6M"] if args.track == "all" else [args.track]
    model_order = list(args.models) if args.models else list(cfg["auditing"]["flagging_models"])
    models_cfg = cfg["foundation_models"]
    rates = [float(r) for r in cfg["corruptions"]["noise_rates"]]
    corruptions_dir = Path(cfg["paths"]["corruptions_dir"])
    oof_root = Path(cfg["paths"]["oof_dir"])

    df_meta_all = load_octa500_metadata(cfg, tracks=tracks, verify_files=True)

    all_triage_rows: List[Dict[str, Any]] = []
    all_disc_rows: List[Dict[str, Any]] = []
    tail_summary_rows: List[Dict[str, Any]] = []
    cal_summary_rows: List[Dict[str, Any]] = []
    sample_dfs: Dict[Tuple[str, str, int], pd.DataFrame] = {}

    for trk in tracks:
        eff_tau = float(cfg.get("reference_metric", {}).get("nsd_tau_px", {}).get(trk, get_default_nsd_tau_px(trk)))
        sp = load_split_manifest(cfg, track=trk)
        df_trk = df_meta_all[df_meta_all["track"] == trk].copy()
        meta_by_id = {int(r["subject_id"]): r for _, r in df_trk.iterrows()}
        oof_masks_dir = oof_root / trk / "oof_masks"
        eval_pool_ids = sorted(int(s) for s in sp["train_pool"])

        for mk in model_order:
            mspec = models_cfg[mk]
            cal_path = _resolve_model_calibration(cfg, out_dir, trk, mk)
            cal_payload: Optional[Dict[str, Any]] = None
            if cal_path is not None:
                with open(cal_path, "r", encoding="utf-8") as f:
                    cal_payload = json.load(f)

            auditor = SAM2MultiBankAuditor.from_auditor_spec(mspec, device=str(device))
            t_b0 = time.perf_counter()
            banks: List[CachedMemoryBank] = []
            for b_name in ("B_1", "B_2", "B_3"):
                b_items = [
                    {
                        "subject_id": int(s),
                        "image": str(meta_by_id[int(s)]["image_path"]),
                        "mask": str(meta_by_id[int(s)]["mask_path"]),
                    }
                    for s in sp["memory_banks"][b_name]
                ]
                banks.append(auditor.build_and_cache_bank(bank_id=f"{trk}_{mk}_{b_name}", ref_items=b_items))
            bank_cache_sec = time.perf_counter() - t_b0

            m_dir = out_dir / trk / mk
            preds_dir = m_dir / "train_pool_preds"
            preds_dir.mkdir(parents=True, exist_ok=True)

            pool_cache: Dict[int, Dict[str, Any]] = {}
            for sid in eval_pool_ids:
                r = meta_by_id[sid]
                t0 = time.perf_counter()
                res = auditor.audit_sample(
                    target_image=r["image_path"], gt_mask=None, banks=banks, fov=trk, nsd_tau_px=eff_tau
                )
                dt = time.perf_counter() - t0
                cons_path = preds_dir / f"{sid}_cons.png"
                Image.fromarray((res["consensus_mask"] * 255).astype(np.uint8)).save(cons_path)
                b_preds = res["bank_predictions"]
                pool_cache[sid] = {
                    "bank_masks": [p["binary_mask"] for p in b_preds],
                    "bank_ious": [float(p["pred_iou"]) for p in b_preds],
                    "consensus_mask_path": str(cons_path),
                    "inference_sec": float(dt + bank_cache_sec / max(1, len(eval_pool_ids))),
                }

            del auditor
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if cal_payload is None:
                cal_payload = _calibrate_model_from_pool_cache(
                    cfg=cfg,
                    track=trk,
                    model_key=mk,
                    model_spec=mspec,
                    split_payload=sp,
                    meta_by_id=meta_by_id,
                    pool_cache=pool_cache,
                    eff_tau=eff_tau,
                    cal_out_path=m_dir / "calibration" / f"calibration_{trk}.json",
                    logger=logger,
                )

            locked_th = cal_payload["thresholds"]
            sens_th = cal_payload["sensitivity_thresholds"]
            tau_by_setting = {s_k: float(s_v["tau_ref"]) for s_k, s_v in sens_th.items()}

            cal_summary_rows.append({
                "track": trk,
                "model_key": mk,
                "short_label": str(mspec["short_label"]),
                "input_resolution": int(mspec["input_resolution"]),
                "clean_cal_count": int(cal_payload["clean_cal_count"]),
                "cal_median_aref": round(float(locked_th["median_a_ref"]), 4),
                "cal_mad_minus_aref": round(float(locked_th["mad_minus_a_ref"]), 4),
                "tau_ref_k3": round(float(locked_th["tau_ref"]), 4),
                "clean_cal_fpr_k3": round(float(sens_th["k_3.0"]["clean_cal_fpr"]), 4),
            })

            m_meta = {
                "model_key": mk,
                "model_display": str(mspec["display_name"]),
                "short_label": str(mspec["short_label"]),
                "family": str(mspec["family"]),
                "backbone": str(mspec["backbone"]),
                "input_resolution": int(mspec["input_resolution"]),
            }

            first_rate_df: Optional[pd.DataFrame] = None
            for rate in sorted(rates):
                pct = int(round(rate * 100))
                man_csv = corruptions_dir / f"corruption_manifest_{trk}_{pct}.csv"
                if not man_csv.exists():
                    raise FileNotFoundError(
                        f"Corruption manifest not found: {man_csv}. Run `scripts/03_generate_corruptions.py` first."
                    )
                df_man = pd.read_csv(man_csv)

                recs: List[Dict[str, Any]] = []
                for _, m_row in df_man.iterrows():
                    sid = int(m_row["subject_id"])
                    entry = pool_cache[sid]
                    cand_gt = (np.array(Image.open(str(m_row["active_mask_path"]))) > 0).astype(np.uint8)
                    t_m0 = time.perf_counter()
                    dual = compute_dual_axis_audit_metrics(
                        gt_mask=cand_gt,
                        bank_masks=entry["bank_masks"],
                        bank_ious=entry["bank_ious"],
                        fov=trk,
                        nsd_tau_px=eff_tau,
                    )
                    m_sec = time.perf_counter() - t_m0

                    cons_nonempty = int(dual["consensus_area_px"]) > 0
                    t_cat, t_name = classify_binary_triage(
                        float(dual["a_ref"]), float(locked_th["tau_ref"]), consensus_nonempty=cons_nonempty
                    )
                    sens_cols = {
                        f"triage_cat_{s_k}": int(
                            classify_binary_triage(float(dual["a_ref"]), float(sth["tau_ref"]), consensus_nonempty=cons_nonempty)[0]
                        )
                        for s_k, sth in sens_th.items()
                    }
                    recs.append({
                        **m_meta,
                        "subject_id": sid,
                        "track": trk,
                        "fov": str(m_row["fov"]),
                        "pathology": str(m_row["pathology"]),
                        "clinical_stratum": str(m_row["clinical_stratum"]),
                        "subset_origin": str(m_row["subset_origin"]),
                        "is_natural_tail": int(m_row["is_natural_tail"]),
                        "noise_rate": float(rate),
                        "is_corrupted": int(m_row["is_corrupted"]),
                        "corruption_type": str(m_row["corruption_type"]),
                        "corruption_operator": str(m_row["corruption_operator"]),
                        "severity_tier": str(m_row["severity_tier"]),
                        "true_aref_orig": float(m_row["true_aref_orig"]),
                        "true_dsc_orig": float(m_row["true_dsc_orig"]),
                        "true_nsd_orig": float(m_row["true_nsd_orig"]),
                        "sam2_a_ref": float(dual["a_ref"]),
                        "sam2_a_ext": float(dual["a_ext"]),
                        "sam2_a_nsd": float(dual["a_nsd"]),
                        "sam2_d_hd95": float(dual["d_hd95"]),
                        "sam2_s_int": float(dual["s_int"]),
                        "sam2_s_int_aref": float(dual["s_int_aref"]),
                        "sam2_c_bar": float(dual["c_bar"]),
                        "sam2_s_ref": float(dual["s_ref_anomaly"]),
                        "sam2_s_ref_sint": float(dual["s_ref_sint_anomaly"]),
                        "sam2_s_ext": float(dual["s_ext_anomaly"]),
                        "sam2_triage_cat": int(t_cat),
                        "sam2_triage_name": t_name,
                        "sam2_consensus_mask_path": entry["consensus_mask_path"],
                        "active_mask_path": str(m_row["active_mask_path"]),
                        "orig_mask_path": str(m_row["orig_mask_path"]),
                        "image_path": str(m_row["image_path"]),
                        "sam2_infer_sec": float(entry["inference_sec"] + m_sec),
                        **sens_cols,
                    })

                df_scores = pd.DataFrame(recs).sort_values("subject_id").reset_index(drop=True)
                df_scores.to_csv(out_dir / f"scores_{mk}_{trk}_{pct}.csv", index=False)
                sample_dfs[(trk, mk, pct)] = df_scores
                if first_rate_df is None:
                    first_rate_df = df_scores

                mean_s = float(df_scores["sam2_infer_sec"].mean())
                timing = {k: {"inference_sec_per_image": mean_s} for k in ("sam2_s_ref", "sam2_s_ref_sint", "sam2_s_ext")}
                for row in evaluate_detection_table_for_rate(df_scores, track=trk, noise_rate=rate, timing_by_method=timing):
                    all_disc_rows.append({**m_meta, **row})
                t_rows = evaluate_binary_triage_for_rate(df_scores, track=trk, noise_rate=rate, tau_by_setting=tau_by_setting)
                for row in t_rows:
                    all_triage_rows.append({**m_meta, **row})

                lk3 = [r for r in t_rows if r["triage_setting"] == "locked_k_3.0"][0]
                logger.info(
                    f"[{trk} {pct}% | {mspec['short_label']}] k=3.0 (tau={lk3['tau_ref']:.4f}): "
                    f"SynthRec={lk3['synthetic_recall']*100:.1f}% | CleanFPR={lk3['clean_nontail_fpr']*100:.1f}% | "
                    f"TailFlag={lk3['natural_tail_flag_rate']*100:.1f}% | F1={lk3['f1_vs_clean_nontail']:.4f}"
                )

            assert first_rate_df is not None
            df_t = first_rate_df[first_rate_df["is_natural_tail"] == 1].copy()
            t_audit_rows = []
            for _, r in df_t.iterrows():
                sid = int(r["subject_id"])
                p1_mask_p = oof_masks_dir / f"{sid}.png"
                dsc_p1 = float("nan")
                if p1_mask_p.exists() and os.path.exists(str(r["sam2_consensus_mask_path"])):
                    p1_bin = (np.array(Image.open(p1_mask_p)) > 0).astype(np.uint8)
                    s2_bin = (np.array(Image.open(str(r["sam2_consensus_mask_path"]))) > 0).astype(np.uint8)
                    dsc_p1 = compute_binary_dsc(s2_bin, p1_bin, empty_value=0.0)
                t_audit_rows.append({
                    **m_meta,
                    "subject_id": sid,
                    "track": trk,
                    "disease": str(r["pathology"]),
                    "sam2_a_ref": round(float(r["sam2_a_ref"]), 4),
                    "dsc_model_vs_oof": round(dsc_p1, 4) if np.isfinite(dsc_p1) else float("nan"),
                    "triage_cat_k3": int(r["sam2_triage_cat"]),
                })
            df_tail_m = pd.DataFrame(t_audit_rows)
            df_tail_m.to_csv(m_dir / f"natural_tail_audit_{trk}.csv", index=False)
            n_f = int((df_tail_m["triage_cat_k3"] == 1).sum()) if len(df_tail_m) else 0
            n_conv = int(((df_tail_m["triage_cat_k3"] == 1) & (df_tail_m["dsc_model_vs_oof"] >= 0.88)).sum()) if len(df_tail_m) else 0
            tail_summary_rows.append({
                **m_meta,
                "track": trk,
                "natural_tail_count": int(len(df_tail_m)),
                "flagged_at_k3": n_f,
                "flag_rate_k3": round(float(n_f / max(1, len(df_tail_m))), 4),
                "convergent_gt_errors": n_conv,
                "mean_model_a_ref": round(float(df_tail_m["sam2_a_ref"].mean()), 4) if len(df_tail_m) else float("nan"),
            })

    df_cal_summary = pd.DataFrame(cal_summary_rows)
    df_triage = pd.DataFrame(all_triage_rows)
    df_disc = pd.DataFrame(all_disc_rows)
    df_tail = pd.DataFrame(tail_summary_rows)
    conc_pct = 20 if any(k[2] == 20 for k in sample_dfs.keys()) else sorted({k[2] for k in sample_dfs.keys()})[0]
    df_concordance = compute_flagging_concordance(sample_dfs, model_keys=model_order, tracks=tracks, target_pct=conc_pct)

    csv_paths = {
        "calibration_summary": out_dir / "calibration_summary.csv",
        "triage_operating": out_dir / "triage_operating_metrics.csv",
        "discrimination": out_dir / "discrimination_metrics.csv",
        "natural_tail": out_dir / "natural_tail_summary.csv",
        "concordance": out_dir / "flagging_concordance.csv",
    }
    df_cal_summary.to_csv(csv_paths["calibration_summary"], index=False)
    df_triage.to_csv(csv_paths["triage_operating"], index=False)
    df_disc.to_csv(csv_paths["discrimination"], index=False)
    df_tail.to_csv(csv_paths["natural_tail"], index=False)
    df_concordance.to_csv(csv_paths["concordance"], index=False)

    logger.info(f"Saved multi-foundation flagging tables to {out_dir}")

    with tracker.start_run("04_Audit_Flagging"):
        tracker.set_tags({"stage": "audit_flagging", "models": ",".join(model_order), "tracks": ",".join(tracks)})
        for p in csv_paths.values():
            tracker.log_artifact(str(p), artifact_path="tables")


if __name__ == "__main__":
    main()
