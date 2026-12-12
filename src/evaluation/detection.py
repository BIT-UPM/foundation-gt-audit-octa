"""
src/evaluation/detection.py
Continuous corruption discrimination (AUROC, AUPRC, Optimal F1, Precision@Recall=0.90),
discrete calibrated binary triage operating points across `k in {2.0..4.0}`, and
cross-model flagging concordance tables.
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


METHOD_DISPLAY_NAMES: Dict[str, str] = {
    "sam2_s_ref": "Multi-Bank Composite (1 - A_ref)",
    "sam2_s_ref_sint": "Multi-Bank Weighted ((1 - A_ref) * S_int)",
    "sam2_s_ext": "Multi-Bank Dice-Only (1 - DSC)",
}


def compute_binary_detection_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Computes AUROC, AUPRC, Optimal F1, and Precision@Recall>=0.90."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)

    if len(np.unique(y)) < 2:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "optimal_f1": float("nan"),
            "precision_at_recall_90": float("nan"),
        }

    auroc = float(roc_auc_score(y, s))
    auprc = float(average_precision_score(y, s))
    prec, rec, _ = precision_recall_curve(y, s)

    denom = prec + rec
    f1s = np.divide(2.0 * prec * rec, denom, out=np.zeros_like(denom), where=(denom > 1e-12))
    opt_f1 = float(np.max(f1s))

    valid_r90 = prec[rec >= 0.90]
    prec_at_r90 = float(np.max(valid_r90)) if valid_r90.size > 0 else 0.0

    return {
        "auroc": auroc,
        "auprc": auprc,
        "optimal_f1": opt_f1,
        "precision_at_recall_90": prec_at_r90,
    }


def evaluate_detection_table_for_rate(
    df_scores: pd.DataFrame,
    track: str,
    noise_rate: float,
    timing_by_method: Dict[str, Dict[str, float]],
) -> List[Dict[str, Any]]:
    """Evaluates continuous anomaly scores across clean-negative, all-unmodified, severity, and operator views."""
    clean_nontail = (df_scores["is_corrupted"] == 0) & (df_scores["is_natural_tail"] == 0)
    is_synth = df_scores["is_corrupted"] == 1

    subsets = [
        ("synthetic_vs_clean_nontail", df_scores[is_synth | clean_nontail]),
        ("all_corruptions", df_scores),
        ("severe_only_vs_clean_nontail", df_scores[(df_scores["severity_tier"] == "severe") | clean_nontail]),
        ("moderate_only_vs_clean_nontail", df_scores[(df_scores["severity_tier"] == "moderate") | clean_nontail]),
        ("op_sector_morph", df_scores[(df_scores["corruption_operator"] == "sector_morph") | clean_nontail]),
        ("op_elastic_contour", df_scores[(df_scores["corruption_operator"] == "elastic_contour") | clean_nontail]),
        ("op_spatial_shift", df_scores[(df_scores["corruption_operator"] == "spatial_shift") | clean_nontail]),
    ]

    active_methods = [
        (k, v) for k, v in METHOD_DISPLAY_NAMES.items()
        if k in df_scores.columns and k in timing_by_method
    ]

    rows: List[Dict[str, Any]] = []
    for subset_name, sub_df in subsets:
        y = (sub_df["is_corrupted"].to_numpy() == 1).astype(np.int32)
        n_pos = int(y.sum())
        n_neg = int((y == 0).sum())

        for method_key, method_label in active_methods:
            s = sub_df[method_key].to_numpy(dtype=np.float64)
            m = compute_binary_detection_metrics(y, s)
            t_info = timing_by_method[method_key]
            rows.append({
                "track": track,
                "noise_rate": float(noise_rate),
                "noise_pct": int(round(noise_rate * 100)),
                "target_subset": subset_name,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "method_key": method_key,
                "method_name": method_label,
                "auroc": round(m["auroc"], 4),
                "auprc": round(m["auprc"], 4),
                "optimal_f1": round(m["optimal_f1"], 4),
                "precision_at_recall_90": round(m["precision_at_recall_90"], 4),
                "inference_sec_per_image": round(t_info["inference_sec_per_image"], 4),
            })
    return rows


def evaluate_binary_triage_for_rate(
    df_scores: pd.DataFrame,
    track: str,
    noise_rate: float,
    tau_by_setting: Dict[str, float],
) -> List[Dict[str, Any]]:
    """
    Evaluates calibrated binary triage (`A_ref < tau_ref(k)` or empty consensus => `1: GT Error`)
    separating synthetic recall, clean non-tail FPR, and natural-tail flag rate.
    """
    pct = int(round(noise_rate * 100))
    is_synth = df_scores["is_corrupted"].to_numpy() == 1
    is_tail = df_scores["is_natural_tail"].to_numpy() == 1
    is_clean_nontail = (~is_synth) & (~is_tail)
    is_mod = df_scores["severity_tier"].to_numpy() == "moderate"
    is_sev = df_scores["severity_tier"].to_numpy() == "severe"
    op_arr = df_scores["corruption_operator"].to_numpy()

    col_specs: List[tuple] = [("locked_k_3.0", "sam2_triage_cat")]
    for c in sorted(df_scores.columns):
        if c.startswith("triage_cat_k_"):
            col_specs.append((c.replace("triage_cat_", ""), c))

    out_rows: List[Dict[str, Any]] = []
    for setting_name, col_name in col_specs:
        pred_flag = df_scores[col_name].to_numpy(dtype=np.int32) == 1

        tp_synth = int(np.logical_and(is_synth, pred_flag).sum())
        fn_synth = int(np.logical_and(is_synth, ~pred_flag).sum())
        fp_clean_nt = int(np.logical_and(is_clean_nontail, pred_flag).sum())
        tn_clean_nt = int(np.logical_and(is_clean_nontail, ~pred_flag).sum())
        tail_flagged = int(np.logical_and(is_tail, pred_flag).sum())
        n_tail = int(is_tail.sum())

        prec_nt = float(tp_synth / (tp_synth + fp_clean_nt)) if (tp_synth + fp_clean_nt) > 0 else 0.0
        rec_synth = float(tp_synth / max(1, int(is_synth.sum())))
        f1_nt = float(2.0 * prec_nt * rec_synth / (prec_nt + rec_synth)) if (prec_nt + rec_synth) > 0 else 0.0

        fp_all_unmod = fp_clean_nt + tail_flagged
        prec_all = float(tp_synth / (tp_synth + fp_all_unmod)) if (tp_synth + fp_all_unmod) > 0 else 0.0
        f1_all = float(2.0 * prec_all * rec_synth / (prec_all + rec_synth)) if (prec_all + rec_synth) > 0 else 0.0

        tau_key = "k_3.0" if setting_name == "locked_k_3.0" else setting_name
        tau_val = float(tau_by_setting.get(tau_key, float("nan")))

        out_rows.append({
            "track": track,
            "noise_rate": float(noise_rate),
            "noise_pct": pct,
            "triage_setting": setting_name,
            "tau_ref": round(tau_val, 5) if np.isfinite(tau_val) else float("nan"),
            "n_total_pool": int(len(df_scores)),
            "n_clean_nontail": int(is_clean_nontail.sum()),
            "n_natural_tail": n_tail,
            "n_synthetic": int(is_synth.sum()),
            "tp_synth_flagged": tp_synth,
            "fn_synth_missed": fn_synth,
            "fp_clean_nontail_flagged": fp_clean_nt,
            "tn_clean_nontail_kept": tn_clean_nt,
            "natural_tail_flagged": tail_flagged,
            "natural_tail_flag_rate": round(float(tail_flagged / max(1, n_tail)), 4),
            "clean_nontail_fpr": round(float(fp_clean_nt / max(1, int(is_clean_nontail.sum()))), 4),
            "synthetic_recall": round(rec_synth, 4),
            "moderate_recall": round(float(np.logical_and(is_mod, pred_flag).sum() / max(1, int(is_mod.sum()))), 4),
            "severe_recall": round(float(np.logical_and(is_sev, pred_flag).sum() / max(1, int(is_sev.sum()))), 4),
            "op_sector_morph_recall": round(
                float(np.logical_and(op_arr == "sector_morph", pred_flag).sum() / max(1, int((op_arr == "sector_morph").sum()))), 4
            ),
            "op_elastic_contour_recall": round(
                float(np.logical_and(op_arr == "elastic_contour", pred_flag).sum() / max(1, int((op_arr == "elastic_contour").sum()))), 4
            ),
            "op_spatial_shift_recall": round(
                float(np.logical_and(op_arr == "spatial_shift", pred_flag).sum() / max(1, int((op_arr == "spatial_shift").sum()))), 4
            ),
            "precision_vs_clean_nontail": round(prec_nt, 4),
            "f1_vs_clean_nontail": round(f1_nt, 4),
            "precision_vs_all_unmodified": round(prec_all, 4),
            "f1_vs_all_unmodified": round(f1_all, 4),
        })
    return out_rows


def compute_flagging_concordance(
    sample_dfs: Dict[Tuple[str, str, int], pd.DataFrame],
    model_keys: List[str],
    tracks: List[str],
    target_pct: int = 20,
) -> pd.DataFrame:
    """Computes pairwise agreement rate and Jaccard overlap across foundation models at locked `k=3.0`."""
    rows: List[Dict[str, Any]] = []
    for trk in tracks:
        avail_keys = [mk for mk in model_keys if (trk, mk, target_pct) in sample_dfs]
        for i in range(len(avail_keys)):
            for j in range(i + 1, len(avail_keys)):
                mk_a, mk_b = avail_keys[i], avail_keys[j]
                df_a = sample_dfs[(trk, mk_a, target_pct)].sort_values("subject_id").reset_index(drop=True)
                df_b = sample_dfs[(trk, mk_b, target_pct)].sort_values("subject_id").reset_index(drop=True)

                for scope_name, mask_sel in [
                    (f"train_pool_{target_pct}pct", np.ones(len(df_a), dtype=bool)),
                    ("natural_tail_only", df_a["is_natural_tail"].to_numpy() == 1),
                ]:
                    ya = df_a.loc[mask_sel, "sam2_triage_cat"].to_numpy(dtype=np.int32)
                    yb = df_b.loc[mask_sel, "sam2_triage_cat"].to_numpy(dtype=np.int32)
                    if ya.size == 0:
                        continue
                    agree = float((ya == yb).mean())
                    union = int(np.logical_or(ya == 1, yb == 1).sum())
                    inter = int(np.logical_and(ya == 1, yb == 1).sum())
                    jaccard = float(inter / union) if union > 0 else 1.0

                    rows.append({
                        "track": trk,
                        "scope": scope_name,
                        "n_samples": int(ya.size),
                        "model_a": mk_a,
                        "model_b": mk_b,
                        "flagged_a": int((ya == 1).sum()),
                        "flagged_b": int((yb == 1).sum()),
                        "flagged_both": inter,
                        "agreement_rate": round(agree, 4),
                        "jaccard_flagged": round(jaccard, 4),
                    })
    return pd.DataFrame(rows)
