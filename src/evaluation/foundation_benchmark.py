"""
src/evaluation/foundation_benchmark.py
Controlled 4-model zero-shot foundation factorial on untouched `clean_test`
(`SAM2.1-L@1024`, `SAM2.1-T@1024`, `SAM2.1-T@512`, `MedSAM2-T@512`) and
unmodified `train_pool` zero-shot vs. supervised 2D U-Net OOF evaluation.
"""

import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.auditor.sam2_multibank import CachedMemoryBank, SAM2MultiBankAuditor
from src.calibration.mad_calibrator import snapshot_bank_fingerprints
from src.data.partitioner import verify_split_integrity
from src.evaluation.stats import (
    FULL_CLINICAL_METRICS_DIRECTIONS,
    safe_paired_wilcoxon,
    summarize_full_clean_test,
)
from src.metrics.faz_metrics import (
    compute_clinical_faz_metrics,
    compute_reference_agreement,
    get_default_nsd_tau_px,
)


REF_METRICS = ("a_ref", "dsc", "nsd")

TRAINPOOL_COMPARISON_PAIRS = [
    ("SAM2.1-L@1024 vs 2D U-Net OOF", "sam2_1_large_1024", "supervised_unet_oof"),
    ("SAM2.1-T@1024 vs 2D U-Net OOF", "sam2_1_tiny_1024", "supervised_unet_oof"),
    ("MedSAM2-T@512 vs 2D U-Net OOF", "medsam2_tiny_512", "supervised_unet_oof"),
    ("SAM2.1-L@1024 vs SAM2.1-T@1024", "sam2_1_large_1024", "sam2_1_tiny_1024"),
    ("SAM2.1-L@1024 vs MedSAM2-T@512", "sam2_1_large_1024", "medsam2_tiny_512"),
    ("SAM2.1-T@1024 vs MedSAM2-T@512", "sam2_1_tiny_1024", "medsam2_tiny_512"),
]


def _model_meta_cols(model_key: str, model_spec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model_key": str(model_key),
        "model_display": str(model_spec["display_name"]),
        "short_label": str(model_spec["short_label"]),
        "family": str(model_spec["family"]),
        "backbone": str(model_spec["backbone"]),
        "input_resolution": int(model_spec["input_resolution"]),
    }


def evaluate_foundation_clean_test_on_track(
    track: str,
    model_key: str,
    model_spec: Dict[str, Any],
    split_payload: Dict[str, Any],
    df_meta_track: pd.DataFrame,
    cfg: Dict[str, Any],
    device: torch.device,
    out_model_track_dir: Path,
    logger: logging.Logger,
    limit_test_n: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluates zero-shot multi-bank segmentation on untouched `clean_test` with latency & VRAM stats."""
    track_cfg = cfg["dataset"]["tracks"][track]
    if limit_test_n is None:
        verify_split_integrity(split_payload, track_cfg=track_cfg)

    eff_tau = float(cfg.get("reference_metric", {}).get("nsd_tau_px", {}).get(track, get_default_nsd_tau_px(track)))
    meta_by_id = {int(r["subject_id"]): r for _, r in df_meta_track.iterrows()}
    m_meta = _model_meta_cols(model_key, model_spec)

    out_model_track_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t_load0 = time.perf_counter()
    auditor = SAM2MultiBankAuditor.from_auditor_spec(model_spec, device=str(device))
    load_sec = time.perf_counter() - t_load0
    num_params = int(auditor.num_parameters)

    def make_ref(sid: int) -> Dict[str, Any]:
        r = meta_by_id[sid]
        return {"subject_id": sid, "image": str(r["image_path"]), "mask": str(r["mask_path"])}

    t_b0 = time.perf_counter()
    banks: List[CachedMemoryBank] = []
    for b_name in ("B_1", "B_2", "B_3"):
        b_items = [make_ref(int(s)) for s in split_payload["memory_banks"][b_name]]
        banks.append(auditor.build_and_cache_bank(bank_id=f"{track}_{model_key}_{b_name}", ref_items=b_items))
    bank_cache_sec = time.perf_counter() - t_b0
    pre_fp = snapshot_bank_fingerprints(banks)

    test_ids = sorted(int(s) for s in split_payload["clean_test"])
    if limit_test_n is not None:
        test_ids = test_ids[: int(limit_test_n)]

    preds_dir = out_model_track_dir / "preds_masks"
    preds_dir.mkdir(parents=True, exist_ok=True)
    test_rows: List[Dict[str, Any]] = []

    for sid in test_ids:
        r = meta_by_id[sid]
        gt_bin = auditor.load_binary_mask(r["mask_path"])
        t0 = time.perf_counter()
        res = auditor.audit_sample(
            target_image=r["image_path"],
            gt_mask=gt_bin,
            banks=banks,
            fov=track,
            nsd_tau_px=eff_tau,
        )
        dt = time.perf_counter() - t0
        cons = res["consensus_mask"]
        Image.fromarray((cons * 255).astype(np.uint8)).save(preds_dir / f"{sid}.png")

        clin = compute_clinical_faz_metrics(pred_mask=cons, gt_mask=gt_bin, fov=track, nsd_tau_px=eff_tau)
        b_areas = [int(p["binary_mask"].sum()) for p in res["bank_predictions"]]
        test_rows.append({
            **m_meta,
            "subject_id": sid,
            "track": track,
            "fov": str(r["fov"]),
            "disease": str(r["disease"]),
            "clinical_stratum": str(r["clinical_stratum"]),
            **clin,
            "s_int": float(res["s_int"]),
            "s_int_aref": float(res["s_int_aref"]),
            "c_bar": float(res["c_bar"]),
            "num_empty_banks": int(sum(a <= 0 for a in b_areas)),
            "inference_sec": float(dt),
        })

    post_fp = snapshot_bank_fingerprints(banks)
    max_drift = max(abs(a - b) for k in pre_fp for a, b in zip(pre_fp[k], post_fp[k]))
    if max_drift > 0.0:
        raise RuntimeError(f"[{track} {model_key}] Cached bank mutated (drift={max_drift})!")

    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )

    del auditor
    if device.type == "cuda":
        torch.cuda.empty_cache()

    df_test = pd.DataFrame(test_rows).sort_values("subject_id").reset_index(drop=True)
    df_test.to_csv(out_model_track_dir / "clean_test_preds.csv", index=False)

    summary_stats = summarize_full_clean_test(df_test)
    summary_row = {
        **m_meta,
        "track": track,
        "num_params_m": round(num_params / 1e6, 2),
        "load_sec": round(load_sec, 3),
        "bank_cache_sec": round(bank_cache_sec, 4),
        "clean_test_infer_sec_mean": round(float(df_test["inference_sec"].mean()), 4),
        "peak_vram_mib": round(peak_vram_mib, 1),
        **summary_stats,
        "s_int_mean": round(float(df_test["s_int"].mean()), 5),
        "s_int_aref_mean": round(float(df_test["s_int_aref"].mean()), 5),
        "c_bar_mean": round(float(df_test["c_bar"].mean()), 5),
    }

    logger.info(
        f"[{track} | {model_spec['short_label']}] clean_test: A_ref={summary_row['a_ref_mean']:.4f} "
        f"(DSC={summary_row['dsc_mean']:.4f}, NSD={summary_row['nsd_mean']:.4f}, HD95={summary_row['hd95_mm_mean']:.4f}mm, "
        f"S_int={summary_row['s_int_mean']:.4f}) | {summary_row['clean_test_infer_sec_mean']*1000:.1f} ms/img, {peak_vram_mib:.0f} MiB"
    )
    return {"summary": summary_row, "clean_test_df": df_test}


def compute_clean_test_factorial_wilcoxon(
    clean_test_dfs: Dict[Tuple[str, str], pd.DataFrame],
    tracks: List[str],
) -> pd.DataFrame:
    """
    Computes paired two-sided Wilcoxon signed-rank tests on `clean_test` isolating:
      1. Pure medical fine-tuning (`medsam2_tiny_512` vs `sam2_1_tiny_512`)
      2. Head-to-head vs baseline (`medsam2_tiny_512` vs `sam2_1_large_1024`)
      3. Backbone scale @ 1024 (`sam2_1_tiny_1024` vs `sam2_1_large_1024`)
      4. Input resolution on Tiny (`sam2_1_tiny_512` vs `sam2_1_tiny_1024`)
    """
    comparisons = [
        ("pure_medical_finetuning", "medsam2_tiny_512", "sam2_1_tiny_512"),
        ("medsam2_vs_sam2_large_baseline", "medsam2_tiny_512", "sam2_1_large_1024"),
        ("backbone_scale_tiny_vs_large_1024", "sam2_1_tiny_1024", "sam2_1_large_1024"),
        ("resolution_512_vs_1024_tiny", "sam2_1_tiny_512", "sam2_1_tiny_1024"),
    ]
    metric_specs = list(FULL_CLINICAL_METRICS_DIRECTIONS) + [("s_int", "higher_better")]

    rows: List[Dict[str, Any]] = []
    for trk in tracks:
        for comp_name, lhs_key, rhs_key in comparisons:
            if (trk, lhs_key) not in clean_test_dfs or (trk, rhs_key) not in clean_test_dfs:
                continue
            df_l = clean_test_dfs[(trk, lhs_key)].sort_values("subject_id").reset_index(drop=True)
            df_r = clean_test_dfs[(trk, rhs_key)].sort_values("subject_id").reset_index(drop=True)
            if not np.array_equal(df_l["subject_id"].to_numpy(), df_r["subject_id"].to_numpy()):
                raise AssertionError(f"Mismatched clean_test subject_ids for {trk}: {lhs_key} vs {rhs_key}")

            for m_col, direction in metric_specs:
                lv = df_l[m_col].to_numpy(dtype=np.float64)
                rv = df_r[m_col].to_numpy(dtype=np.float64)
                w = safe_paired_wilcoxon(lv, rv)
                improved = bool(w["mean_diff"] > 0.0) if direction == "higher_better" else bool(w["mean_diff"] < 0.0)
                rows.append({
                    "track": trk,
                    "comparison": comp_name,
                    "lhs_model": lhs_key,
                    "rhs_model": rhs_key,
                    "metric": m_col,
                    "direction": direction,
                    "n_test_subjects": int(len(df_l)),
                    "lhs_mean": round(float(np.nanmean(lv)), 5),
                    "rhs_mean": round(float(np.nanmean(rv)), 5),
                    "mean_diff_lhs_minus_rhs": round(float(w["mean_diff"]), 5),
                    "median_diff_lhs_minus_rhs": round(float(w["median_diff"]), 5),
                    "lhs_better": improved,
                    "p_value": round(float(w["p_value"]), 6),
                    "sig_p_lt_0_05": bool(w["p_value"] < 0.05),
                    "sig_p_lt_0_01": bool(w["p_value"] < 0.01),
                })
    return pd.DataFrame(rows)


def _summarize_ref_block(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": int(len(df))}
    for m in REF_METRICS:
        vals = df[m].to_numpy(dtype=np.float64)
        q25, q75 = np.quantile(vals, [0.25, 0.75]) if vals.size > 0 else (np.nan, np.nan)
        out[f"{m}_mean"] = round(float(np.mean(vals)), 5) if vals.size > 0 else float("nan")
        out[f"{m}_std"] = round(float(np.std(vals, ddof=1 if vals.size > 1 else 0)), 5) if vals.size > 0 else float("nan")
        out[f"{m}_median"] = round(float(np.median(vals)), 5) if vals.size > 0 else float("nan")
        out[f"{m}_iqr"] = round(float(q75 - q25), 5) if vals.size > 0 else float("nan")
    return out


def evaluate_trainpool_zeroshot_vs_oof(
    cfg: Dict[str, Any],
    splits: Dict[str, Dict[str, Any]],
    df_meta_all: pd.DataFrame,
    flagging_dir: Path,
    oof_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    tracks: Optional[List[str]] = None,
    model_keys: Optional[List[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Evaluates zero-shot multi-bank consensus predictions of foundation models against
    5-fold supervised 2D U-Net OOF predictions (if available) on each track's `train_pool`,
    stratified by Clean Pool vs. Natural Tail and per pathology.
    """
    models_cfg = cfg["foundation_models"]
    target_tracks = tracks or ["3M", "6M"]
    target_models = list(model_keys or cfg["trainpool_zeroshot"]["models"])

    label_map = {"supervised_unet_oof": "2D U-Net OOF (Supervised)"}
    for mk in target_models:
        label_map[mk] = f"{models_cfg[mk]['short_label']} (Zero-Shot)"

    per_scan_rows: List[Dict[str, Any]] = []
    has_oof = bool(oof_dfs)

    for trk in target_tracks:
        sp = splits[trk]
        tau_px = float(cfg.get("reference_metric", {}).get("nsd_tau_px", {}).get(trk, get_default_nsd_tau_px(trk)))
        tail_set = {int(s) for s in sp["natural_tail"]}
        pool_ids = sorted(int(s) for s in sp["train_pool"])

        df_meta_trk = df_meta_all[df_meta_all["track"] == trk].set_index("subject_id")
        df_oof_trk = oof_dfs[trk].set_index("subject_id") if (oof_dfs and trk in oof_dfs) else None

        for sid in pool_ids:
            m_row = df_meta_trk.loc[sid]
            gt_path = str(m_row["mask_path"])
            gt_bin = (np.array(Image.open(gt_path)) > 0).astype(np.uint8)
            is_tail = int(sid in tail_set)
            sub_lbl = "Natural Tail" if is_tail else "Clean Pool"

            if df_oof_trk is not None and sid in df_oof_trk.index:
                oof_r = df_oof_trk.loc[sid]
                per_scan_rows.append({
                    "track": trk,
                    "fov": str(sp["fov"]),
                    "nsd_tau_px": tau_px,
                    "subject_id": sid,
                    "disease": str(m_row["disease"]),
                    "clinical_stratum": str(m_row["clinical_stratum"]),
                    "is_natural_tail": is_tail,
                    "subset_label": sub_lbl,
                    "model_key": "supervised_unet_oof",
                    "model_label": label_map["supervised_unet_oof"],
                    "model_type": "Supervised (5-Fold OOF)",
                    "a_ref": round(float(oof_r["a_ref"]), 6),
                    "dsc": round(float(oof_r["dsc"]), 6),
                    "nsd": round(float(oof_r["nsd"]), 6),
                })

            for mk in target_models:
                pred_path = flagging_dir / trk / mk / "train_pool_preds" / f"{sid}_cons.png"
                if not pred_path.exists():
                    raise FileNotFoundError(
                        f"Missing cached zero-shot consensus mask: {pred_path}. "
                        "Run `scripts/04_audit_flagging.py` first."
                    )
                pr_bin = (np.array(Image.open(pred_path)) > 0).astype(np.uint8)
                res = compute_reference_agreement(pr_bin, gt_bin, fov=trk, tau_px=tau_px, empty_value=0.0)
                per_scan_rows.append({
                    "track": trk,
                    "fov": str(sp["fov"]),
                    "nsd_tau_px": tau_px,
                    "subject_id": sid,
                    "disease": str(m_row["disease"]),
                    "clinical_stratum": str(m_row["clinical_stratum"]),
                    "is_natural_tail": is_tail,
                    "subset_label": sub_lbl,
                    "model_key": mk,
                    "model_label": label_map[mk],
                    "model_type": "Zero-Shot (3-Bank Consensus)",
                    "a_ref": round(float(res["a_ref"]), 6),
                    "dsc": round(float(res["dsc"]), 6),
                    "nsd": round(float(res["nsd"]), 6),
                })

    df_per_scan = pd.DataFrame(per_scan_rows)
    ordered_keys = (["supervised_unet_oof"] if has_oof else []) + target_models

    summary_rows: List[Dict[str, Any]] = []
    for trk in target_tracks:
        sub_t = df_per_scan[df_per_scan["track"] == trk]
        for mk in ordered_keys:
            sub_m = sub_t[sub_t["model_key"] == mk]
            if len(sub_m) == 0:
                continue
            sub_cl = sub_m[sub_m["is_natural_tail"] == 0]
            sub_tl = sub_m[sub_m["is_natural_tail"] == 1]
            all_st = _summarize_ref_block(sub_m)
            cl_st = _summarize_ref_block(sub_cl)
            tl_st = _summarize_ref_block(sub_tl)
            summary_rows.append({
                "track": trk,
                "model_key": mk,
                "model_label": label_map[mk],
                "model_type": str(sub_m["model_type"].iloc[0]),
                "n_train_pool": all_st["n"],
                "n_clean": cl_st["n"],
                "n_natural_tail": tl_st["n"],
                "a_ref_mean": all_st["a_ref_mean"],
                "a_ref_std": all_st["a_ref_std"],
                "a_ref_median": all_st["a_ref_median"],
                "dsc_mean": all_st["dsc_mean"],
                "dsc_std": all_st["dsc_std"],
                "dsc_median": all_st["dsc_median"],
                "nsd_mean": all_st["nsd_mean"],
                "nsd_std": all_st["nsd_std"],
                "nsd_median": all_st["nsd_median"],
                "clean_a_ref_mean": cl_st["a_ref_mean"],
                "clean_dsc_mean": cl_st["dsc_mean"],
                "clean_nsd_mean": cl_st["nsd_mean"],
                "tail_a_ref_mean": tl_st["a_ref_mean"],
                "tail_dsc_mean": tl_st["dsc_mean"],
                "tail_nsd_mean": tl_st["nsd_mean"],
            })

    wilcoxon_rows: List[Dict[str, Any]] = []
    for trk in target_tracks:
        sub_t = df_per_scan[df_per_scan["track"] == trk]
        for cohort_name, c_mask in [
            ("train_pool (All)", np.ones(len(sub_t), dtype=bool)),
            ("Clean Pool", (sub_t["is_natural_tail"] == 0).to_numpy()),
            ("Natural Tail", (sub_t["is_natural_tail"] == 1).to_numpy()),
        ]:
            sub_c = sub_t[c_mask]
            for comp_name, lhs_k, rhs_k in TRAINPOOL_COMPARISON_PAIRS:
                dfl = sub_c[sub_c["model_key"] == lhs_k].sort_values("subject_id")
                dfr = sub_c[sub_c["model_key"] == rhs_k].sort_values("subject_id")
                if len(dfl) == 0 or len(dfl) != len(dfr):
                    continue
                for m_col in REF_METRICS:
                    lv = dfl[m_col].to_numpy(dtype=np.float64)
                    rv = dfr[m_col].to_numpy(dtype=np.float64)
                    w = safe_paired_wilcoxon(lv, rv)
                    wilcoxon_rows.append({
                        "track": trk,
                        "cohort": cohort_name,
                        "comparison": comp_name,
                        "lhs_model": lhs_k,
                        "rhs_model": rhs_k,
                        "metric": m_col,
                        "n_pairs": int(len(lv)),
                        "lhs_mean": round(float(np.mean(lv)), 5),
                        "rhs_mean": round(float(np.mean(rv)), 5),
                        "mean_diff_lhs_minus_rhs": round(float(w["mean_diff"]), 5),
                        "median_diff_lhs_minus_rhs": round(float(w["median_diff"]), 5),
                        "p_value": round(float(w["p_value"]), 6),
                        "sig_p_lt_0_05": bool(w["p_value"] < 0.05),
                        "sig_p_lt_0_01": bool(w["p_value"] < 0.01),
                    })

    path_rows: List[Dict[str, Any]] = []
    for trk in target_tracks:
        sub_t = df_per_scan[df_per_scan["track"] == trk]
        for dis in sorted(sub_t["disease"].unique().tolist()):
            sub_d = sub_t[sub_t["disease"] == dis]
            for mk in ordered_keys:
                sub_m = sub_d[sub_d["model_key"] == mk]
                if len(sub_m) == 0:
                    continue
                st = _summarize_ref_block(sub_m)
                path_rows.append({
                    "track": trk,
                    "disease": dis,
                    "model_key": mk,
                    "model_label": label_map[mk],
                    "n_scans": st["n"],
                    "a_ref_mean": st["a_ref_mean"],
                    "a_ref_std": st["a_ref_std"],
                    "a_ref_median": st["a_ref_median"],
                    "dsc_mean": st["dsc_mean"],
                    "dsc_std": st["dsc_std"],
                    "dsc_median": st["dsc_median"],
                    "nsd_mean": st["nsd_mean"],
                    "nsd_std": st["nsd_std"],
                    "nsd_median": st["nsd_median"],
                })

    return {
        "per_scan": df_per_scan,
        "summary": pd.DataFrame(summary_rows),
        "wilcoxon": pd.DataFrame(wilcoxon_rows),
        "pathology": pd.DataFrame(path_rows),
    }
