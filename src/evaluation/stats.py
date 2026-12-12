"""
src/evaluation/stats.py
Paired two-sided Wilcoxon signed-rank tests, technical segmentation summaries,
and Scenario D post-hoc audit accounting.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


TECHNICAL_METRICS_DIRECTIONS = [
    ("a_ref", "higher_better"),
    ("dsc", "higher_better"),
    ("nsd", "higher_better"),
    ("hd95_mm", "lower_better"),
]

FULL_CLINICAL_METRICS_DIRECTIONS = [
    ("a_ref", "higher_better"),
    ("dsc", "higher_better"),
    ("nsd", "higher_better"),
    ("hd95_mm", "lower_better"),
    ("area_mae_mm2", "lower_better"),
    ("circularity_mae", "lower_better"),
]


def safe_paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """
    Computes paired two-sided Wilcoxon signed-rank test on `(x_i, y_i)`.
    Replaces non-finite HD95 values with a finite penalty (`10.0 mm`) so empty-mask
    failures are properly penalized rather than silently dropped.
    """
    xa = np.asarray(x, dtype=np.float64).copy()
    ya = np.asarray(y, dtype=np.float64).copy()
    xa = np.where(np.isfinite(xa), xa, 10.0)
    ya = np.where(np.isfinite(ya), ya, 10.0)
    diffs = xa - ya
    if np.all(np.abs(diffs) < 1e-12):
        return {
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "wilcoxon_stat": 0.0,
            "p_value": 1.0,
        }
    res = wilcoxon(xa, ya, zero_method="wilcox", alternative="two-sided")
    return {
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "wilcoxon_stat": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def summarize_technical_clean_test(df_preds: pd.DataFrame) -> Dict[str, Any]:
    """Summarizes technical segmentation metrics (`A_ref`, `DSC`, `NSD_tau`, `HD95`) on `clean_test`."""
    hd_mm = df_preds["hd95_mm"].to_numpy(dtype=np.float64)
    fin_mm = hd_mm[np.isfinite(hd_mm)]
    return {
        "n_test": int(len(df_preds)),
        "a_ref_mean": round(float(df_preds["a_ref"].mean()), 5),
        "a_ref_std": round(float(df_preds["a_ref"].std()), 5),
        "a_ref_median": round(float(df_preds["a_ref"].median()), 5),
        "dsc_mean": round(float(df_preds["dsc"].mean()), 5),
        "dsc_std": round(float(df_preds["dsc"].std()), 5),
        "nsd_mean": round(float(df_preds["nsd"].mean()), 5),
        "nsd_std": round(float(df_preds["nsd"].std()), 5),
        "hd95_mm_mean": round(float(fin_mm.mean()), 5) if fin_mm.size > 0 else float("nan"),
        "hd95_mm_median": round(float(np.median(fin_mm)), 5) if fin_mm.size > 0 else float("nan"),
    }


def summarize_full_clean_test(df_preds: pd.DataFrame) -> Dict[str, Any]:
    """Summarizes all 6 segmentation + clinical FAZ biomarker metrics on `clean_test`."""
    hd_px = df_preds["hd95_px"].to_numpy(dtype=np.float64)
    hd_mm = df_preds["hd95_mm"].to_numpy(dtype=np.float64)
    fin_px = hd_px[np.isfinite(hd_px)]
    fin_mm = hd_mm[np.isfinite(hd_mm)]
    n_empty = int((df_preds["pred_area_mm2"].to_numpy(dtype=np.float64) <= 0.0).sum())
    return {
        "n_test": int(len(df_preds)),
        "num_empty_preds": n_empty,
        "a_ref_mean": round(float(df_preds["a_ref"].mean()), 5),
        "a_ref_std": round(float(df_preds["a_ref"].std()), 5),
        "a_ref_median": round(float(df_preds["a_ref"].median()), 5),
        "dsc_mean": round(float(df_preds["dsc"].mean()), 5),
        "dsc_std": round(float(df_preds["dsc"].std()), 5),
        "dsc_median": round(float(df_preds["dsc"].median()), 5),
        "nsd_mean": round(float(df_preds["nsd"].mean()), 5),
        "nsd_std": round(float(df_preds["nsd"].std()), 5),
        "nsd_median": round(float(df_preds["nsd"].median()), 5),
        "hd95_px_mean": round(float(fin_px.mean()), 4) if fin_px.size > 0 else float("nan"),
        "hd95_mm_mean": round(float(fin_mm.mean()), 5) if fin_mm.size > 0 else float("nan"),
        "hd95_mm_median": round(float(np.median(fin_mm)), 5) if fin_mm.size > 0 else float("nan"),
        "area_mae_mm2_mean": round(float(df_preds["area_mae_mm2"].mean()), 5),
        "circularity_mae_mean": round(float(df_preds["circularity_mae"].mean()), 5),
    }


def compute_ablation_wilcoxon_table(
    preds_by_key: Dict[str, pd.DataFrame],
    tracks: List[str],
    seed: int,
    noise_pcts: List[int],
    primary_k: float = 3.0,
    scenario_d_k_int: float = 2.0,
    primary_k_by_track: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Computes paired two-sided Wilcoxon tests across Scenarios A, B, C, and D on `clean_test`."""
    k_by_trk = primary_k_by_track or {t: float(primary_k) for t in tracks}
    rows: List[Dict[str, Any]] = []
    for trk in tracks:
        tk = float(k_by_trk[trk])
        a_key = f"{trk}_A_raw_s{seed}"
        df_a = preds_by_key[a_key].sort_values("subject_id").reset_index(drop=True) if a_key in preds_by_key else None
        for pct in noise_pcts:
            b_key = f"{trk}_B_noisy_{pct}_s{seed}"
            c_key = f"{trk}_C_audited_filtered_{pct}_k_{tk:.1f}_s{seed}"
            d_key = f"{trk}_D_repaired_{pct}_k_{tk:.1f}_kint_{scenario_d_k_int:.1f}_s{seed}"
            df_b = preds_by_key[b_key].sort_values("subject_id").reset_index(drop=True) if b_key in preds_by_key else None
            df_c = preds_by_key[c_key].sort_values("subject_id").reset_index(drop=True) if c_key in preds_by_key else None
            df_d = preds_by_key[d_key].sort_values("subject_id").reset_index(drop=True) if d_key in preds_by_key else None

            pairs = []
            if df_c is not None and df_b is not None:
                pairs.append(("C_audited_vs_B_noisy", "C_audited_filtered", "B_noisy", df_c, df_b))
            if df_c is not None and df_a is not None:
                pairs.append(("C_audited_vs_A_raw", "C_audited_filtered", "A_raw", df_c, df_a))
            if df_d is not None and df_b is not None:
                pairs.append(("D_repaired_vs_B_noisy", "D_repaired", "B_noisy", df_d, df_b))
            if df_d is not None and df_c is not None:
                pairs.append(("D_repaired_vs_C_audited", "D_repaired", "C_audited_filtered", df_d, df_c))
            if df_d is not None and df_a is not None:
                pairs.append(("D_repaired_vs_A_raw", "D_repaired", "A_raw", df_d, df_a))

            for comp, lhs_c, rhs_c, df_l, df_r in pairs:
                for m_col, direction in TECHNICAL_METRICS_DIRECTIONS:
                    lv = df_l[m_col].to_numpy(dtype=np.float64)
                    rv = df_r[m_col].to_numpy(dtype=np.float64)
                    w = safe_paired_wilcoxon(lv, rv)
                    improved = bool(w["mean_diff"] > 0.0) if direction == "higher_better" else bool(w["mean_diff"] < 0.0)
                    rec_pct = float("nan")
                    if comp in ("C_audited_vs_B_noisy", "D_repaired_vs_B_noisy") and df_a is not None:
                        am = float(np.nanmean(df_a[m_col].to_numpy(dtype=np.float64)))
                        bm = float(np.nanmean(rv))
                        lm = float(np.nanmean(lv))
                        denom = (am - bm) if direction == "higher_better" else (bm - am)
                        num = (lm - bm) if direction == "higher_better" else (bm - lm)
                        if abs(denom) > 1e-6:
                            rec_pct = round(100.0 * num / denom, 2)

                    rows.append({
                        "track": trk,
                        "noise_pct": int(pct),
                        "comparison": comp,
                        "lhs_condition": lhs_c,
                        "rhs_condition": rhs_c,
                        "metric": m_col,
                        "direction": direction,
                        "n_test_subjects": int(len(df_l)),
                        "lhs_mean": round(float(np.nanmean(lv)), 5),
                        "rhs_mean": round(float(np.nanmean(rv)), 5),
                        "mean_diff_lhs_minus_rhs": round(float(w["mean_diff"]), 5),
                        "median_diff_lhs_minus_rhs": round(float(w["median_diff"]), 5),
                        "direction_improved": improved,
                        "p_value": round(float(w["p_value"]), 6),
                        "sig_p_lt_0_05": bool(w["p_value"] < 0.05),
                        "sig_p_lt_0_01": bool(w["p_value"] < 0.01),
                        "noise_gap_recovery_pct": rec_pct if np.isfinite(rec_pct) else "",
                    })
    return pd.DataFrame(rows)


def build_scenario_d_audit_df(run_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """Builds the post-hoc Scenario D repair audit table summarizing replacement vs. discard quality."""
    audit_rows: List[Dict[str, Any]] = []
    for r in run_rows:
        if r.get("condition") != "D_repaired":
            continue
        ph = r.get("posthoc_audit_breakdown", {}) or {}
        audit_rows.append({
            "track": r["track"],
            "noise_pct": int(r["noise_pct"]),
            "k": float(r["k"]),
            "k_int": float(r.get("k_int", 2.0)),
            "tau_ref": r.get("tau_ref"),
            "tau_int": r.get("tau_int"),
            "n_pool": int(r["n_pool"]),
            "n_trained": int(r["n_trained"]),
            "n_replaced": int(r.get("n_replaced", 0)),
            "n_discarded": int(r["n_dropped"]),
            "synth_total": ph.get("synth_total", 0),
            "synth_replaced": ph.get("synth_replaced", 0),
            "synth_discarded": ph.get("synth_dropped", 0),
            "fp_replaced": int(ph.get("tail_replaced", 0)) + int(ph.get("clean_nontail_replaced", 0)),
            "fp_discarded": int(ph.get("tail_dropped", 0)) + int(ph.get("clean_nontail_dropped", 0)),
            "tail_replaced": ph.get("tail_replaced", 0),
            "tail_discarded": ph.get("tail_dropped", 0),
            "mean_rep_all_sam_aref": ph.get("mean_replaced_sam_aref_vs_orig"),
            "mean_rep_corr_sam_aref": ph.get("mean_replaced_corr_sam_aref_vs_orig"),
            "mean_rep_corr_gt_aref": ph.get("mean_replaced_corr_gt_aref_vs_orig"),
            "mean_rep_fp_sam_aref": ph.get("mean_replaced_fp_sam_aref_vs_orig"),
            "mean_dis_all_sam_aref": ph.get("mean_discarded_sam_aref_vs_orig"),
        })
    if not audit_rows:
        return pd.DataFrame()
    return pd.DataFrame(audit_rows).sort_values(["track", "noise_pct"]).reset_index(drop=True)


def build_optimal_vs_locked_df(
    preds_by_key: Dict[str, pd.DataFrame],
    locked_ablation_dir: Path,
    tracks: List[str],
    seed: int,
    k_by_trk: Dict[str, float],
    locked_k: float,
    noise_pcts: List[int],
    k_int: float,
) -> pd.DataFrame:
    """Computes paired Wilcoxon tests comparing optimal-k (`k*`) vs locked `k=3.0` on `clean_test`."""
    rows: List[Dict[str, Any]] = []
    for trk in tracks:
        tk = float(k_by_trk[trk])
        for pct in noise_pcts:
            pairs = [
                (
                    "C_audited_filtered",
                    f"{trk}_C_audited_filtered_{pct}_k_{tk:.1f}_s{seed}",
                    f"{trk}_C_audited_filtered_{pct}_k_{locked_k:.1f}_s{seed}",
                ),
                (
                    "D_repaired",
                    f"{trk}_D_repaired_{pct}_k_{tk:.1f}_kint_{k_int:.1f}_s{seed}",
                    f"{trk}_D_repaired_{pct}_k_{locked_k:.1f}_kint_{k_int:.1f}_s{seed}",
                ),
            ]
            for cond, opt_key, lck_key in pairs:
                lck_csv = locked_ablation_dir / trk / "runs" / lck_key / "clean_test_preds.csv"
                if opt_key not in preds_by_key or not lck_csv.exists():
                    continue
                dfo = preds_by_key[opt_key].sort_values("subject_id").reset_index(drop=True)
                dfl = pd.read_csv(lck_csv).sort_values("subject_id").reset_index(drop=True)
                for m_col, direction in TECHNICAL_METRICS_DIRECTIONS:
                    ov = dfo[m_col].to_numpy(dtype=np.float64)
                    lv = dfl[m_col].to_numpy(dtype=np.float64)
                    w = safe_paired_wilcoxon(ov, lv)
                    improved = bool(w["mean_diff"] > 0.0) if direction == "higher_better" else bool(w["mean_diff"] < 0.0)
                    rows.append({
                        "track": trk,
                        "noise_pct": int(pct),
                        "condition": cond,
                        "optimal_k": tk,
                        "locked_k": locked_k,
                        "metric": m_col,
                        "optimal_k_mean": round(float(np.nanmean(ov)), 5),
                        "locked_k3_mean": round(float(np.nanmean(lv)), 5),
                        "diff_opt_minus_locked": round(float(w["mean_diff"]), 5),
                        "improved_vs_k3": improved,
                        "p_value": round(float(w["p_value"]), 6),
                        "sig_p_lt_0_05": bool(w["p_value"] < 0.05),
                    })
    return pd.DataFrame(rows)
