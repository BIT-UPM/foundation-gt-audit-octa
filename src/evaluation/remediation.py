"""
src/evaluation/remediation.py
Blind whole-`train_pool` Ground-Truth Triage, Filtering (Scenario C), and
Internal-Agreement-Gated Repair (Scenario D) Engine.

CRITICAL INVARIANT (Zero Corruption-Oracle Leakage):
  `C_audited_filtered` and `D_repaired` triage ALL scans in `train_pool` (`149` in 3M,
  `231` in 6M) blindly using ONLY:
    - Observed active mask (`active_mask_path`),
    - Frozen auditor agreement (`sam2_a_ref`, `sam2_s_int_aref`, `sam2_consensus_mask_path`), and
    - Locked `clean_cal` thresholds (`tau_ref(k)`, `tau_int(k_int)`).
  Zero oracle columns (`is_corrupted`, `is_natural_tail`, `subset_origin`, `orig_mask_path`,
  `corruption_operator`, `true_aref_orig`, `true_dsc_orig`) are permitted during training-set
  construction.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from src.metrics.faz_metrics import classify_binary_triage, compute_reference_agreement


def build_blind_triage_table(
    df_observed_pool: pd.DataFrame,
    auditor_scores_df: pd.DataFrame,
    tau_ref: float,
) -> pd.DataFrame:
    """Constructs a strictly blind binary triage table across `train_pool` with zero oracle columns."""
    allowed_obs_cols = [
        "subject_id",
        "track",
        "fov",
        "pathology",
        "clinical_stratum",
        "image_path",
        "active_mask_path",
    ]
    missing = [c for c in allowed_obs_cols if c not in df_observed_pool.columns]
    if missing:
        raise KeyError(f"Missing required observed pool columns: {missing}")

    obs_blind = df_observed_pool[allowed_obs_cols].sort_values("subject_id").reset_index(drop=True).copy()
    obs_blind = obs_blind.rename(columns={"active_mask_path": "train_mask_path"})

    s2_cols = [
        "subject_id",
        "sam2_a_ref",
        "sam2_s_int",
        "sam2_c_bar",
        "sam2_consensus_mask_path",
    ]
    if "sam2_s_int_aref" in auditor_scores_df.columns:
        s2_cols.append("sam2_s_int_aref")
    s2_blind = auditor_scores_df[s2_cols].sort_values("subject_id").reset_index(drop=True).copy()

    if len(obs_blind) != len(s2_blind) or not (obs_blind["subject_id"].to_numpy() == s2_blind["subject_id"].to_numpy()).all():
        raise AssertionError("Observed pool subject_ids do not match auditor score table 1-to-1!")

    merged = pd.merge(obs_blind, s2_blind, on="subject_id", how="inner")

    triage_cats: List[int] = []
    triage_names: List[str] = []
    cons_nonempty_list: List[bool] = []
    for _, r in merged.iterrows():
        cons_arr = np.array(Image.open(str(r["sam2_consensus_mask_path"])))
        cons_nonempty = bool((cons_arr > 0).any())
        c_id, c_name = classify_binary_triage(
            a_ref=float(r["sam2_a_ref"]),
            tau_ref=float(tau_ref),
            consensus_nonempty=cons_nonempty,
        )
        triage_cats.append(int(c_id))
        triage_names.append(str(c_name))
        cons_nonempty_list.append(cons_nonempty)

    merged["assigned_triage_cat"] = triage_cats
    merged["assigned_triage_name"] = triage_names
    merged["consensus_nonempty"] = cons_nonempty_list

    forbidden = {
        "is_corrupted", "corruption_type", "corruption_subtype", "corruption_operator",
        "is_natural_tail", "subset_origin", "true_aref_orig", "true_dsc_orig", "true_nsd_orig",
        "orig_mask_path",
    }
    assert forbidden.isdisjoint(set(merged.columns)), "Forbidden oracle column leaked into blind triage table!"
    return merged


def construct_condition_training_set(
    condition: str,
    track: str,
    df_manifest_full: pd.DataFrame,
    auditor_scores_df: Optional[pd.DataFrame] = None,
    tau_ref: Optional[float] = None,
    tau_int: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Constructs exact MONAI training items for the 4 downstream ablation scenarios:
      - `A_raw`: Uncorrupted `train_pool` (0% synthetic noise; keeps unmodified `natural_tail`).
      - `B_noisy`: Unaudited noisy `train_pool` (`active_mask_path`).
      - `C_audited_filtered`: Blindly audits `train_pool` at `tau_ref`; discards `1: GT Error`; keeps `0: Clean GT`.
      - `D_repaired`: Blindly audits `train_pool` at `tau_ref`; keeps `0: Clean GT`; for `1: GT Error`,
        replaces mask with consensus pseudo-label if `sam2_s_int_aref >= tau_int` (and consensus non-empty),
        otherwise discards the sample.
    """
    df_sorted = df_manifest_full.sort_values("subject_id").reset_index(drop=True)
    n_pool = int(len(df_sorted))

    if condition == "A_raw":
        items = [
            {
                "subject_id": int(r["subject_id"]),
                "track": str(r["track"]),
                "fov": str(r["fov"]),
                "disease": str(r["pathology"]),
                "clinical_stratum": str(r["clinical_stratum"]),
                "image": str(r["image_path"]),
                "label": str(r["orig_mask_path"]),
                "label_is_encoded": False,
            }
            for _, r in df_sorted.iterrows()
        ]
        stats = {
            "condition": condition,
            "n_pool": n_pool,
            "n_trained": len(items),
            "n_dropped": 0,
            "n_replaced": 0,
            "n_kept": len(items),
            "kept_subject_ids": [int(x["subject_id"]) for x in items],
            "triage_counts": {"0_clean_gt": len(items), "1_gt_error": 0},
        }
        return items, stats

    if condition == "B_noisy":
        items = [
            {
                "subject_id": int(r["subject_id"]),
                "track": str(r["track"]),
                "fov": str(r["fov"]),
                "disease": str(r["pathology"]),
                "clinical_stratum": str(r["clinical_stratum"]),
                "image": str(r["image_path"]),
                "label": str(r["active_mask_path"]),
                "label_is_encoded": False,
            }
            for _, r in df_sorted.iterrows()
        ]
        stats = {
            "condition": condition,
            "n_pool": n_pool,
            "n_trained": len(items),
            "n_dropped": 0,
            "n_replaced": 0,
            "n_kept": len(items),
            "kept_subject_ids": [int(x["subject_id"]) for x in items],
            "triage_counts": {"0_clean_gt": len(items), "1_gt_error": 0},
        }
        return items, stats

    if condition not in ("C_audited_filtered", "D_repaired"):
        raise ValueError(f"Unsupported ablation condition '{condition}'.")
    if auditor_scores_df is None or tau_ref is None:
        raise ValueError(f"{condition} requires `auditor_scores_df` and `tau_ref`.")
    if condition == "D_repaired":
        if tau_int is None:
            raise ValueError("D_repaired requires `tau_int` calibrated on clean_cal s_int_aref.")
        if "sam2_s_int_aref" not in auditor_scores_df.columns:
            raise KeyError("D_repaired requires `sam2_s_int_aref` column in `auditor_scores_df`.")

    blind_df = build_blind_triage_table(
        df_observed_pool=df_sorted,
        auditor_scores_df=auditor_scores_df,
        tau_ref=float(tau_ref),
    )

    items: List[Dict[str, Any]] = []
    n_dropped = 0
    n_replaced = 0
    n_kept_unflagged = 0
    replaced_ids: List[int] = []
    discarded_ids: List[int] = []

    for _, r in blind_df.iterrows():
        sid = int(r["subject_id"])
        tcat = int(r["assigned_triage_cat"])
        if tcat == 1:
            if condition == "D_repaired":
                s_int_val = float(r["sam2_s_int_aref"])
                cons_ok = bool(r["consensus_nonempty"])
                if cons_ok and s_int_val >= float(tau_int):
                    n_replaced += 1
                    replaced_ids.append(sid)
                    items.append({
                        "subject_id": sid,
                        "track": str(r["track"]),
                        "fov": str(r["fov"]),
                        "disease": str(r["pathology"]),
                        "clinical_stratum": str(r["clinical_stratum"]),
                        "image": str(r["image_path"]),
                        "label": str(r["sam2_consensus_mask_path"]),
                        "label_is_encoded": False,
                    })
                else:
                    n_dropped += 1
                    discarded_ids.append(sid)
                continue
            n_dropped += 1
            discarded_ids.append(sid)
            continue

        n_kept_unflagged += 1
        items.append({
            "subject_id": sid,
            "track": str(r["track"]),
            "fov": str(r["fov"]),
            "disease": str(r["pathology"]),
            "clinical_stratum": str(r["clinical_stratum"]),
            "image": str(r["image_path"]),
            "label": str(r["train_mask_path"]),
            "label_is_encoded": False,
        })

    if len(items) == 0:
        raise RuntimeError(f"{track} {condition}: filtering dropped 100% of training samples!")

    kept_ids = sorted(int(x["subject_id"]) for x in items)
    replaced_set = set(replaced_ids)
    discarded_set = set(discarded_ids)

    # Post-hoc oracle accounting (strictly logged AFTER constructing blind training items)
    is_synth = df_sorted["is_corrupted"].to_numpy() == 1
    is_tail = df_sorted["is_natural_tail"].to_numpy() == 1
    is_clean_nt = (~is_synth) & (~is_tail)
    is_rep = df_sorted["subject_id"].isin(replaced_set).to_numpy()
    is_dis = df_sorted["subject_id"].isin(discarded_set).to_numpy()

    posthoc: Dict[str, Any] = {
        "synth_total": int(is_synth.sum()),
        "synth_dropped": int(np.logical_and(is_synth, is_dis).sum()),
        "synth_replaced": int(np.logical_and(is_synth, is_rep).sum()),
        "tail_total": int(is_tail.sum()),
        "tail_dropped": int(np.logical_and(is_tail, is_dis).sum()),
        "tail_replaced": int(np.logical_and(is_tail, is_rep).sum()),
        "clean_nontail_total": int(is_clean_nt.sum()),
        "clean_nontail_dropped": int(np.logical_and(is_clean_nt, is_dis).sum()),
        "clean_nontail_replaced": int(np.logical_and(is_clean_nt, is_rep).sum()),
    }

    if condition == "D_repaired" and (len(replaced_set) > 0 or len(discarded_set) > 0):
        cons_map = dict(zip(blind_df["subject_id"].astype(int), blind_df["sam2_consensus_mask_path"].astype(str)))
        rep_all_q, rep_corr_q, rep_corr_gt_q, rep_fp_q, dis_all_q = [], [], [], [], []
        for _, mrow in df_sorted.iterrows():
            sid = int(mrow["subject_id"])
            if sid not in replaced_set and sid not in discarded_set:
                continue
            m_sam = (np.array(Image.open(cons_map[sid]).convert("L")) > 127).astype(np.uint8)
            m_orig = (np.array(Image.open(str(mrow["orig_mask_path"])).convert("L")) > 127).astype(np.uint8)
            q_val = float(compute_reference_agreement(m_sam, m_orig, fov=track)["a_ref"])
            if sid in replaced_set:
                rep_all_q.append(q_val)
                if int(mrow["is_corrupted"]) == 1:
                    rep_corr_q.append(q_val)
                    rep_corr_gt_q.append(float(mrow["true_aref_orig"]))
                else:
                    rep_fp_q.append(q_val)
            else:
                dis_all_q.append(q_val)
        posthoc.update({
            "mean_replaced_sam_aref_vs_orig": round(float(np.mean(rep_all_q)), 5) if rep_all_q else float("nan"),
            "mean_replaced_corr_sam_aref_vs_orig": round(float(np.mean(rep_corr_q)), 5) if rep_corr_q else float("nan"),
            "mean_replaced_corr_gt_aref_vs_orig": round(float(np.mean(rep_corr_gt_q)), 5) if rep_corr_gt_q else float("nan"),
            "mean_replaced_fp_sam_aref_vs_orig": round(float(np.mean(rep_fp_q)), 5) if rep_fp_q else float("nan"),
            "mean_discarded_sam_aref_vs_orig": round(float(np.mean(dis_all_q)), 5) if dis_all_q else float("nan"),
        })

    stats = {
        "condition": condition,
        "n_pool": n_pool,
        "n_trained": len(items),
        "n_dropped": n_dropped,
        "n_replaced": n_replaced,
        "n_kept": n_kept_unflagged,
        "kept_subject_ids": kept_ids,
        "replaced_subject_ids": sorted(replaced_ids),
        "discarded_subject_ids": sorted(discarded_ids),
        "triage_counts": {
            "0_clean_gt": int(n_kept_unflagged),
            "1_gt_error_replaced": int(n_replaced),
            "1_gt_error_discarded": int(n_dropped),
            "1_gt_error": int(n_replaced + n_dropped),
        },
        "posthoc_audit_breakdown": posthoc,
    }
    return items, stats


def build_clean_test_items(
    split_payload: Dict[str, Any],
    df_meta_track: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """Builds strictly untouched `clean_test` items (`36` in 3M, `54` in 6M) verifying zero leakage."""
    test_ids = sorted(int(x) for x in split_payload["clean_test"])
    forbidden = set(
        split_payload["train_pool"]
        + split_payload["clean_cal"]
        + split_payload["natural_tail"]
        + split_payload["memory_banks"]["B_1"]
        + split_payload["memory_banks"]["B_2"]
        + split_payload["memory_banks"]["B_3"]
    )
    if set(test_ids).intersection(forbidden):
        raise AssertionError("clean_test overlaps train_pool, clean_cal, natural_tail, or memory_banks!")

    df_test = df_meta_track[df_meta_track["subject_id"].isin(test_ids)].sort_values("subject_id").reset_index(drop=True)
    return [
        {
            "subject_id": int(r["subject_id"]),
            "track": str(r["track"]),
            "fov": str(r["fov"]),
            "disease": str(r["disease"]),
            "clinical_stratum": str(r["clinical_stratum"]),
            "fold": -1,
            "image": str(r["image_path"]),
            "label": str(r["mask_path"]),
            "label_is_encoded": False,
        }
        for _, r in df_test.iterrows()
    ]
