"""
src/calibration/mad_calibrator.py
Distribution-free single-threshold calibration on `clean_cal` (25% of cohort: 50 in 3M, 75 in 6M):
  1. External agreement threshold: `tau_ref(k) = Median(A_ref_cal) - k * MAD_-(A_ref_cal)`
     for locked `k = 3.0` and sensitivity grid `k in [2.0, 2.5, 3.0, 3.5, 4.0]`.
  2. Internal agreement threshold for Scenario D repair gating:
     `tau_int(k_int) = Median(S_int_Aref_cal) - k_int * MAD_-(S_int_Aref_cal)` (`k_int = 2.0`).
  3. Automated auditor verification tests: zero empty/NaN outputs, memory-bank cache
     immutability, deterministic repeatability, bank-order permutation invariance, and
     strict `A_ref` monotonicity across rigid translations (`0, 4, 10, 20, 40 px`).
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image

from src.auditor.sam2_multibank import CachedMemoryBank, SAM2MultiBankAuditor
from src.data.partitioner import verify_split_integrity
from src.metrics.faz_metrics import (
    calibrate_internal_aref_threshold,
    calibrate_single_aref_threshold,
    classify_binary_triage,
    compute_binary_dsc,
    compute_dual_axis_audit_metrics,
    compute_hd95,
    compute_reference_agreement,
    get_default_nsd_tau_px,
    get_native_spacing_mm,
)


def snapshot_bank_fingerprints(banks: List[CachedMemoryBank]) -> Dict[str, List[float]]:
    """Computes L2 norm fingerprints of cached bank tensors to prove zero state mutation."""
    snap: Dict[str, List[float]] = {}
    for b in banks:
        vals: List[float] = []
        for f_idx in sorted(b.cond_frame_outputs.keys()):
            out = b.cond_frame_outputs[f_idx]
            vals.append(float(out["maskmem_features"].float().norm().item()))
            vals.append(float(out["obj_ptr"].float().norm().item()))
        snap[b.bank_id] = vals
    return snap


def calibrate_auditor_for_track(
    track: str,
    auditor: SAM2MultiBankAuditor,
    split_payload: Dict[str, Any],
    df_meta_track: pd.DataFrame,
    cfg: Dict[str, Any],
    out_track_dir: Path,
    max_cal_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Executes distribution-free Lower-Tail MAD calibration (`tau_ref(k)` and `tau_int(k_int)`)
    plus invariance and spatial-shift monotonicity checks for a single FoV (`3M` or `6M`).
    """
    track_cfg = cfg["dataset"]["tracks"][track]
    verify_split_integrity(split_payload, track_cfg=track_cfg)

    eff_tau = float(cfg.get("reference_metric", {}).get("nsd_tau_px", {}).get(track, get_default_nsd_tau_px(track)))
    meta_by_id = {int(r["subject_id"]): r for _, r in df_meta_track.iterrows()}
    spacing_mm = get_native_spacing_mm(track)

    bank_id_sets = {k: set(v) for k, v in split_payload["memory_banks"].items()}
    all_bank_ids = set().union(*bank_id_sets.values())
    cal_ids = [int(x) for x in split_payload["clean_cal"]]
    if max_cal_samples is not None:
        cal_ids = cal_ids[: int(max_cal_samples)]

    if all_bank_ids.intersection(cal_ids):
        raise AssertionError(f"{track}: overlap between memory_banks and clean_cal!")
    if set(cal_ids).intersection(split_payload["clean_test"]):
        raise AssertionError(f"{track}: overlap between clean_cal and clean_test!")
    if set(cal_ids).intersection(split_payload["natural_tail"]):
        raise AssertionError(f"{track}: overlap between clean_cal and natural_tail!")
    if not set(cal_ids).issubset(set(split_payload["train_pool_clean"])):
        raise AssertionError(f"{track}: clean_cal must be a subset of train_pool_clean!")

    def make_ref_item(sid: int) -> Dict[str, Any]:
        r = meta_by_id[sid]
        return {"subject_id": sid, "image": str(r["image_path"]), "mask": str(r["mask_path"])}

    t_bank0 = time.perf_counter()
    banks: List[CachedMemoryBank] = []
    for b_name in ("B_1", "B_2", "B_3"):
        b_items = [make_ref_item(int(sid)) for sid in split_payload["memory_banks"][b_name]]
        banks.append(auditor.build_and_cache_bank(bank_id=f"{track}_{b_name}", ref_items=b_items))
    bank_cache_sec = time.perf_counter() - t_bank0
    pre_fingerprints = snapshot_bank_fingerprints(banks)

    masks_dir = out_track_dir / "clean_cal_preds"
    masks_dir.mkdir(parents=True, exist_ok=True)

    cal_records: List[Dict[str, Any]] = []
    cached_audit_results: List[Dict[str, Any]] = []
    first_scan_prob_ref: Optional[np.ndarray] = None

    for idx, sid in enumerate(cal_ids):
        row = meta_by_id[sid]
        gt_bin = auditor.load_binary_mask(row["mask_path"])

        t0 = time.perf_counter()
        res = auditor.audit_sample(
            target_image=row["image_path"],
            gt_mask=gt_bin,
            banks=banks,
            fov=track,
            nsd_tau_px=eff_tau,
        )
        infer_sec = time.perf_counter() - t0

        if idx == 0:
            first_scan_prob_ref = res["mean_prob_map"].copy()

        b_preds = res["bank_predictions"]
        b_masks = [p["binary_mask"] for p in b_preds]
        b_ious = [float(p["pred_iou"]) for p in b_preds]
        cons_mask = res["consensus_mask"]

        Image.fromarray((cons_mask * 255).astype(np.uint8)).save(masks_dir / f"{sid}_cons.png")
        hd95_mm = compute_hd95(gt_bin, cons_mask, spacing=spacing_mm)
        b_arefs = [
            compute_reference_agreement(gt_bin, bm, fov=track, tau_px=eff_tau, empty_value=0.0)["a_ref"]
            for bm in b_masks
        ]

        cal_records.append({
            "subject_id": sid,
            "track": track,
            "fov": track_cfg["fov_label"],
            "disease": str(row["disease"]),
            "clinical_stratum": str(row["clinical_stratum"]),
            "a_ref": float(res["a_ref"]),
            "a_ext": float(res["a_ext"]),
            "a_nsd": float(res["a_nsd"]),
            "nsd_tau_px": float(eff_tau),
            "d_hd95": float(res["d_hd95"]),
            "d_hd95_mm": float(hd95_mm),
            "s_int": float(res["s_int"]),
            "s_int_aref": float(res["s_int_aref"]),
            "c_bar": float(res["c_bar"]),
            "s_ref_anomaly": float(res["s_ref_anomaly"]),
            "s_ref_sint_anomaly": float(res["s_ref_sint_anomaly"]),
            "aref_b1_gt": float(b_arefs[0]),
            "aref_b2_gt": float(b_arefs[1]),
            "aref_b3_gt": float(b_arefs[2]),
            "iou_b1": b_ious[0],
            "iou_b2": b_ious[1],
            "iou_b3": b_ious[2],
            "gt_area_px": int(gt_bin.sum()),
            "consensus_area_px": int(cons_mask.sum()),
            "b1_area_px": int(b_masks[0].sum()),
            "b2_area_px": int(b_masks[1].sum()),
            "b3_area_px": int(b_masks[2].sum()),
            "inference_sec": float(infer_sec),
        })
        cached_audit_results.append({
            "subject_id": sid,
            "gt_bin": gt_bin,
            "bank_masks": b_masks,
            "bank_ious": b_ious,
        })

    df_cal = pd.DataFrame(cal_records)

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
    for k_val in k_grid:
        s_key = f"k_{k_val:.1f}"
        th_k = calibrate_single_aref_threshold(
            a_ref_clean=df_cal["a_ref"].to_numpy(),
            a_dsc_clean=df_cal["a_ext"].to_numpy(),
            a_nsd_clean=df_cal["a_nsd"].to_numpy(),
            s_int_clean=df_cal["s_int"].to_numpy(),
            c_bar_clean=df_cal["c_bar"].to_numpy(),
            k=k_val,
            fallback_quantile=fb_q,
        )
        n_flagged_k = int(
            sum(
                classify_binary_triage(
                    float(r["a_ref"]),
                    th_k["tau_ref"],
                    consensus_nonempty=(int(r["consensus_area_px"]) > 0),
                )[0] == 1
                for _, r in df_cal.iterrows()
            )
        )
        th_k["clean_cal_flagged_count"] = n_flagged_k
        th_k["clean_cal_fpr"] = round(float(n_flagged_k / max(1, len(df_cal))), 5)
        sensitivity_grid[s_key] = th_k

    cats, cat_names = [], []
    for _, r in df_cal.iterrows():
        c_id, c_name = classify_binary_triage(
            a_ref=float(r["a_ref"]),
            tau_ref=locked_thresholds["tau_ref"],
            consensus_nonempty=(int(r["consensus_area_px"]) > 0),
        )
        cats.append(c_id)
        cat_names.append(c_name)
    df_cal["triage_cat"] = cats
    df_cal["triage_name"] = cat_names

    # Automated pipeline verification checks
    has_empty_pred = bool(
        (df_cal["consensus_area_px"] <= 0).any()
        or (df_cal["b1_area_px"] <= 0).any()
        or (df_cal["b2_area_px"] <= 0).any()
        or (df_cal["b3_area_px"] <= 0).any()
    )
    has_nan_metric = bool(
        df_cal[["a_ref", "a_ext", "a_nsd", "d_hd95", "s_int", "s_int_aref", "c_bar"]].isna().any().any()
        or (~np.isfinite(df_cal["d_hd95"].to_numpy())).any()
    )
    if has_empty_pred or has_nan_metric:
        raise RuntimeError(
            f"{track}: calibration empty-tensor/NaN check failed (empty={has_empty_pred}, nan={has_nan_metric})"
        )

    post_fingerprints = snapshot_bank_fingerprints(banks)
    max_fp_drift = max(
        abs(a - b)
        for k in pre_fingerprints
        for a, b in zip(pre_fingerprints[k], post_fingerprints[k])
    )
    if max_fp_drift > 0.0:
        raise RuntimeError(f"{track}: cached memory bank state mutated during inference (drift={max_fp_drift})!")

    first_sid = cal_ids[0]
    first_row = meta_by_id[first_sid]
    re_res = auditor.audit_sample(
        first_row["image_path"], first_row["mask_path"], banks=banks, fov=track, nsd_tau_px=eff_tau
    )
    assert first_scan_prob_ref is not None
    repeat_max_diff = float(np.max(np.abs(re_res["mean_prob_map"] - first_scan_prob_ref)))
    if repeat_max_diff > 1e-6:
        raise RuntimeError(f"{track}: cached inference non-deterministic (repeat_max_diff={repeat_max_diff})!")

    b1_rev_items = list(reversed([make_ref_item(int(s)) for s in split_payload["memory_banks"]["B_1"]]))
    b1_rev = auditor.build_and_cache_bank(f"{track}_B1_rev_check", b1_rev_items)
    perm_res = auditor.audit_sample(
        first_row["image_path"], first_row["mask_path"], banks=[b1_rev, banks[1], banks[2]], fov=track, nsd_tau_px=eff_tau
    )
    perm_prob_diff = float(
        np.max(np.abs(perm_res["bank_predictions"][0]["prob_map"] - re_res["bank_predictions"][0]["prob_map"]))
    )
    perm_mask_dsc = compute_binary_dsc(
        perm_res["bank_predictions"][0]["binary_mask"],
        re_res["bank_predictions"][0]["binary_mask"],
    )
    if perm_prob_diff >= 1e-3 or perm_mask_dsc <= 0.999:
        raise RuntimeError(
            f"{track}: bank permutation invariance failed (prob_diff={perm_prob_diff}, dsc={perm_mask_dsc})"
        )

    shifts_px = [int(x) for x in cal_cfg.get("shift_test_px", [0, 4, 10, 20, 40])]
    shift_curve: List[Dict[str, float]] = []
    prev_mean = float("inf")
    prev_median = float("inf")

    for sh in shifts_px:
        sh_arefs, sh_dscs, sh_nsds = [], [], []
        for item in cached_audit_results:
            gt_orig = item["gt_bin"].copy()
            if sh == 0:
                gt_tmp = gt_orig
            else:
                gt_tmp = np.zeros_like(gt_orig)
                if sh < gt_orig.shape[1]:
                    gt_tmp[:, sh:] = gt_orig[:, : gt_orig.shape[1] - sh]
            m = compute_dual_axis_audit_metrics(
                gt_mask=gt_tmp,
                bank_masks=item["bank_masks"],
                bank_ious=item["bank_ious"],
                fov=track,
                nsd_tau_px=eff_tau,
            )
            sh_arefs.append(float(m["a_ref"]))
            sh_dscs.append(float(m["a_ext"]))
            sh_nsds.append(float(m["a_nsd"]))

        arr_ref = np.array(sh_arefs, dtype=np.float64)
        mean_v = float(arr_ref.mean())
        med_v = float(np.median(arr_ref))
        q25_v = float(np.percentile(arr_ref, 25))
        q75_v = float(np.percentile(arr_ref, 75))
        frac_flagged = float((arr_ref < locked_thresholds["tau_ref"]).mean())

        if not (mean_v < prev_mean and med_v < prev_median):
            raise RuntimeError(
                f"{track}: synthetic shift A_ref monotonicity failed at shift={sh}px "
                f"(mean {mean_v:.4f} vs {prev_mean:.4f}, median {med_v:.4f} vs {prev_median:.4f})"
            )
        prev_mean = mean_v
        prev_median = med_v

        shift_curve.append({
            "shift_px": float(sh),
            "mean_a_ref": mean_v,
            "median_a_ref": med_v,
            "q25_a_ref": q25_v,
            "q75_a_ref": q75_v,
            "mean_a_dsc": float(np.mean(sh_dscs)),
            "mean_a_nsd": float(np.mean(sh_nsds)),
            "frac_below_tau_ref": frac_flagged,
        })

    unit_tests_summary = {
        "zero_empty_tensors_verified": True,
        "zero_nan_metrics_verified": True,
        "bank_cache_immutability_max_drift": float(max_fp_drift),
        "cached_repeatability_max_prob_diff": float(repeat_max_diff),
        "bank_permutation_max_prob_diff": float(perm_prob_diff),
        "bank_permutation_mask_dsc": float(perm_mask_dsc),
        "synthetic_translation_monotonicity_verified": True,
        "synthetic_shift_curve": shift_curve,
    }

    n_clean_0 = int((df_cal["triage_cat"] == 0).sum())
    n_err_1 = int((df_cal["triage_cat"] == 1).sum())
    triage_counts = {
        "0_clean_gt": n_clean_0,
        "1_gt_error": n_err_1,
        "clean_cal_fpr": round(float(n_err_1 / max(1, len(df_cal))), 5),
    }

    calibration_payload = {
        "schema_version": "1.0",
        "track": track,
        "fov": track_cfg["fov_label"],
        "native_resolution": list(track_cfg["native_size"]),
        "spacing_mm": float(spacing_mm[0]),
        "nsd_tau_px": eff_tau,
        "model_id": auditor.hf_model_id,
        "uniform_tpos_enc": auditor.uniform_tpos_enc,
        "num_banks": 3,
        "bank_size": 5,
        "memory_banks": split_payload["memory_banks"],
        "clean_cal_count": int(len(df_cal)),
        "clean_cal_ids": cal_ids,
        "timing": {
            "bank_cache_sec": round(float(bank_cache_sec), 4),
            "mean_inference_sec_per_scan": round(float(df_cal["inference_sec"].mean()), 4),
            "total_clean_cal_inference_sec": round(float(df_cal["inference_sec"].sum()), 4),
        },
        "clean_cal_summary_stats": {
            "a_ref_mean": float(df_cal["a_ref"].mean()),
            "a_ref_std": float(df_cal["a_ref"].std()),
            "a_ref_min": float(df_cal["a_ref"].min()),
            "a_ref_max": float(df_cal["a_ref"].max()),
            "a_ext_mean": float(df_cal["a_ext"].mean()),
            "a_ext_median": float(df_cal["a_ext"].median()),
            "a_nsd_mean": float(df_cal["a_nsd"].mean()),
            "a_nsd_median": float(df_cal["a_nsd"].median()),
            "s_int_mean": float(df_cal["s_int"].mean()),
            "s_int_aref_mean": float(df_cal["s_int_aref"].mean()),
            "d_hd95_mean_px": float(df_cal["d_hd95"].mean()),
            "c_bar_mean": float(df_cal["c_bar"].mean()),
        },
        "thresholds": locked_thresholds,
        "internal_thresholds": internal_thresholds,
        "sensitivity_thresholds": sensitivity_grid,
        "clean_cal_triage_counts": triage_counts,
        "unit_tests": unit_tests_summary,
    }

    out_track_dir.mkdir(parents=True, exist_ok=True)
    cal_csv_path = out_track_dir.parent / f"clean_cal_metrics_{track}.csv"
    cal_json_path = out_track_dir.parent / f"calibration_{track}.json"
    df_cal.to_csv(cal_csv_path, index=False)
    with open(cal_json_path, "w", encoding="utf-8") as f:
        json.dump(calibration_payload, f, indent=2)

    return {
        "df_cal": df_cal,
        "calibration_payload": calibration_payload,
        "cal_csv_path": str(cal_csv_path),
        "cal_json_path": str(cal_json_path),
    }
