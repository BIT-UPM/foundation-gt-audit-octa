"""
src/data/partitioner.py
Deterministic zero-leakage cohort partitioning based on 5-fold stratified OOF composite agreement:
  1. Ranks scans by ascending OOF `A_ref` (tie-break: ascending `DSC`, descending `HD95`,
     ascending `subject_id`) to identify the bottom 10% `natural_tail` (`20` in 3M, `30` in 6M)
     and the remaining 90% `clean_pool` (`180` in 3M, `270` in 6M).
  2. Extracts strictly isolated `memory_banks` (M=3, |B_m|=5 -> 15 scans; never returned to
     `train_pool`) and `clean_test` (20% of `clean_pool` -> `36` in 3M, `54` in 6M).
  3. Samples `clean_cal` = 25% of total cohort (`50` in 3M, `75` in 6M) stratified by
     `clinical_stratum` strictly from remaining non-tail clean scans (`train_pool_clean`:
     `129` in 3M, `201` in 6M).
  4. Returns both `clean_cal` and unmodified `natural_tail` into `train_pool` (`149` in 3M,
     `231` in 6M), verifying zero leakage across all disjoint boundaries.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from src.metrics.faz_metrics import get_default_nsd_tau_px


def assign_oof_cv_folds(df_track: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Assigns deterministic 5-fold CV stratified by raw `disease` (falling back to `clinical_stratum`)."""
    df = df_track.sort_values("subject_id").reset_index(drop=True).copy()
    raw_counts = df["disease"].value_counts()
    strat_col = "disease" if int(raw_counts.min()) >= n_splits else "clinical_stratum"

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(df), dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(skf.split(df["subject_id"], df[strat_col])):
        folds[val_idx] = fold_idx
    df["fold"] = folds
    return df


def _choose_strat_labels(df: pd.DataFrame, min_count: int = 2) -> pd.Series:
    """Chooses disease stratification labels while merging rare strata (< min_count) cleanly."""
    counts = df["disease"].value_counts()
    rare_diseases = set(counts[counts < min_count].index.tolist())
    if not rare_diseases:
        strat = df["disease"].astype(str).copy()
    else:
        affected_strata = set(
            df.loc[df["disease"].isin(rare_diseases), "clinical_stratum"].astype(str).tolist()
        )
        strat = df.apply(
            lambda r: str(r["clinical_stratum"]) if str(r["clinical_stratum"]) in affected_strata else str(r["disease"]),
            axis=1,
        )

    while int(strat.value_counts().min()) < min_count and strat.nunique() > 1:
        vc = strat.value_counts()
        smallest_cls = str(vc.index[-1])
        candidates = [str(c) for c in vc.index[:-1] if str(c) != "NORMAL"] or [str(vc.index[-2])]
        strat = strat.replace({smallest_cls: candidates[-1]})
    return strat


def _build_joint_train_fold_labels(df_train: pd.DataFrame, n_splits: int = 5) -> pd.Series:
    """Constructs stratification labels balancing both `is_natural_tail` and `clinical_stratum`."""
    joint = df_train.apply(
        lambda r: f"TAIL__{r['clinical_stratum']}" if int(r["is_natural_tail"]) == 1 else f"CLEAN__{r['clinical_stratum']}",
        axis=1,
    )
    vc = joint.value_counts()
    rare_tail = [k for k, c in vc.items() if str(k).startswith("TAIL__") and int(c) < n_splits]
    if rare_tail:
        joint = joint.apply(lambda s: "TAIL__ALL" if str(s).startswith("TAIL__") else str(s))

    while int(joint.value_counts().min()) < n_splits and joint.nunique() > 1:
        vc = joint.value_counts()
        smallest = str(vc.index[-1])
        prefix = "TAIL__" if smallest.startswith("TAIL__") else "CLEAN__"
        same_prefix = [str(c) for c in vc.index[:-1] if str(c).startswith(prefix) and "NORMAL" not in str(c)]
        if not same_prefix:
            same_prefix = [str(c) for c in vc.index[:-1] if str(c).startswith(prefix)]
        target = same_prefix[-1] if same_prefix else str(vc.index[-2])
        joint = joint.replace({smallest: target})

    return joint


def construct_zero_leakage_splits(
    df_oof: pd.DataFrame,
    track: str,
    config: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Constructs and verifies zero-leakage cohort partitions from 5-fold OOF predictions."""
    track_cfg = config["dataset"]["tracks"][track]
    part_cfg = config["partitioning"]
    eff_tau = float(config.get("reference_metric", {}).get("nsd_tau_px", {}).get(track, get_default_nsd_tau_px(track)))

    n_total = len(df_oof)
    tail_rate = float(part_cfg["tail_exclusion_rate"])
    n_tail = int(round(n_total * tail_rate))
    num_banks = int(part_cfg["num_banks"])
    bank_size = int(part_cfg["bank_size"])
    test_frac = float(part_cfg["clean_test_fraction"])
    cal_total_frac = float(part_cfg.get("clean_cal_total_fraction", 0.25))
    cal_size = int(round(n_total * cal_total_frac))

    df_sorted = df_oof.sort_values(
        by=["a_ref", "dsc", "hd95_px", "subject_id"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)

    df_tail = df_sorted.iloc[:n_tail].copy()
    df_clean = df_sorted.iloc[n_tail:].sort_values("subject_id").reset_index(drop=True).copy()
    n_clean = len(df_clean)
    n_test = int(round(n_clean * test_frac))

    rng = np.random.default_rng(seed + (300 if track == "3M" else 600))
    quotas: Dict[str, int] = {str(k): int(v) for k, v in track_cfg["bank_quota_per_stratum"].items()}
    if sum(quotas.values()) != bank_size:
        raise ValueError(f"{track}: bank_quota_per_stratum sum {sum(quotas.values())} != bank_size {bank_size}")

    banks: Dict[str, List[int]] = {f"B_{m}": [] for m in range(1, num_banks + 1)}
    used_bank_ids = set()

    for stratum_name, quota in quotas.items():
        stratum_pool = df_clean[df_clean["clinical_stratum"] == stratum_name]["subject_id"].tolist()
        needed = quota * num_banks
        if len(stratum_pool) < needed + 2:
            raise RuntimeError(
                f"{track}: stratum '{stratum_name}' has only {len(stratum_pool)} clean scans, "
                f"insufficient for {needed} bank slots + test/train."
            )
        chosen = rng.choice(stratum_pool, size=needed, replace=False).tolist()
        for m in range(num_banks):
            slice_ids = sorted(int(x) for x in chosen[m * quota : (m + 1) * quota])
            banks[f"B_{m + 1}"].extend(slice_ids)
            used_bank_ids.update(slice_ids)

    for b_key in banks:
        banks[b_key] = sorted(banks[b_key])

    df_rem1 = df_clean[~df_clean["subject_id"].isin(used_bank_ids)].sort_values("subject_id").reset_index(drop=True)

    strat_test = _choose_strat_labels(df_rem1, min_count=2)
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=n_test, random_state=seed + 11)
    keep_idx, test_idx = next(sss_test.split(df_rem1["subject_id"], strat_test))
    df_test = df_rem1.iloc[test_idx].sort_values("subject_id").reset_index(drop=True)
    df_train_clean = df_rem1.iloc[keep_idx].sort_values("subject_id").reset_index(drop=True)

    if cal_size >= len(df_train_clean):
        raise ValueError(f"{track}: clean_cal size {cal_size} >= train_pool_clean size {len(df_train_clean)}")
    strat_cal = df_train_clean["clinical_stratum"].astype(str)
    if int(strat_cal.value_counts().min()) < 2:
        strat_cal = _choose_strat_labels(df_train_clean, min_count=2)
    sss_cal = StratifiedShuffleSplit(n_splits=1, test_size=cal_size, random_state=seed + 23)
    noncal_idx, cal_idx = next(sss_cal.split(df_train_clean["subject_id"], strat_cal))
    df_cal = df_train_clean.iloc[cal_idx].sort_values("subject_id").reset_index(drop=True)
    df_train_noncal = df_train_clean.iloc[noncal_idx].sort_values("subject_id").reset_index(drop=True)

    df_train_clean_flagged = df_train_clean.copy()
    df_train_clean_flagged["is_natural_tail"] = 0
    df_tail_flagged = df_tail.copy()
    df_tail_flagged["is_natural_tail"] = 1
    df_train_full = pd.concat([df_train_clean_flagged, df_tail_flagged], ignore_index=True)
    df_train_full = df_train_full.sort_values("subject_id").reset_index(drop=True)

    n_train_folds = 5
    train_strat = _build_joint_train_fold_labels(df_train_full, n_splits=n_train_folds)
    skf_train = StratifiedKFold(n_splits=n_train_folds, shuffle=True, random_state=seed + 37)
    train_pool_folds: Dict[str, List[int]] = {}
    for f_idx, (_, v_idx) in enumerate(skf_train.split(df_train_full["subject_id"], train_strat)):
        train_pool_folds[f"fold_{f_idx}"] = sorted(int(x) for x in df_train_full.iloc[v_idx]["subject_id"].tolist())

    cal_set = set(int(x) for x in df_cal["subject_id"].tolist())
    tail_set = set(int(x) for x in df_tail["subject_id"].tolist())
    train_subset_origin: Dict[str, str] = {}
    for sid in df_train_full["subject_id"].astype(int).tolist():
        if sid in tail_set:
            train_subset_origin[str(sid)] = "natural_tail"
        elif sid in cal_set:
            train_subset_origin[str(sid)] = "clean_cal"
        else:
            train_subset_origin[str(sid)] = "train_clean_noncal"

    split_payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "track": track,
        "fov": track_cfg["fov_label"],
        "seed": int(seed),
        "nsd_tau_px": eff_tau,
        "tail_exclusion_rate": tail_rate,
        "clean_cal_total_fraction": cal_total_frac,
        "return_cal_to_train_pool": True,
        "return_tail_to_train_pool": True,
        "oof_tail_cutoff_aref": float(df_tail["a_ref"].max()),
        "oof_clean_min_aref": float(df_clean["a_ref"].min()),
        "counts": {
            "total": int(n_total),
            "natural_tail": int(len(df_tail)),
            "clean_pool": int(n_clean),
            "memory_banks_total": int(sum(len(v) for v in banks.values())),
            "clean_test": int(len(df_test)),
            "train_pool_clean": int(len(df_train_clean)),
            "clean_cal": int(len(df_cal)),
            "train_clean_noncal": int(len(df_train_noncal)),
            "train_pool": int(len(df_train_full)),
        },
        "memory_banks": banks,
        "clean_test": [int(x) for x in df_test["subject_id"].tolist()],
        "clean_cal": [int(x) for x in df_cal["subject_id"].tolist()],
        "train_clean_noncal": [int(x) for x in df_train_noncal["subject_id"].tolist()],
        "train_pool_clean": [int(x) for x in df_train_clean["subject_id"].tolist()],
        "natural_tail": [int(x) for x in df_tail.sort_values("subject_id")["subject_id"].tolist()],
        "natural_tail_ranked_asc": [int(x) for x in df_tail["subject_id"].tolist()],
        "train_pool": [int(x) for x in df_train_full["subject_id"].tolist()],
        "train_subset_origin": train_subset_origin,
        "train_pool_5fold_val_ids": train_pool_folds,
        "stratification_breakdown": {},
    }

    subset_specs = [
        ("memory_banks", sorted(int(s) for ids in banks.values() for s in ids)),
        ("clean_test", split_payload["clean_test"]),
        ("clean_cal", split_payload["clean_cal"]),
        ("train_clean_noncal", split_payload["train_clean_noncal"]),
        ("train_pool_clean", split_payload["train_pool_clean"]),
        ("natural_tail", split_payload["natural_tail"]),
        ("train_pool", split_payload["train_pool"]),
    ]
    for sub_name, id_list in subset_specs:
        grp = df_oof[df_oof["subject_id"].isin(set(id_list))]
        split_payload["stratification_breakdown"][sub_name] = {
            "count": int(len(grp)),
            "disease": {str(k): int(v) for k, v in grp["disease"].value_counts().items()},
            "clinical_stratum": {str(k): int(v) for k, v in grp["clinical_stratum"].value_counts().items()},
            "mean_oof_aref": round(float(grp["a_ref"].mean()), 5),
            "min_oof_aref": round(float(grp["a_ref"].min()), 5),
            "mean_oof_dsc": round(float(grp["dsc"].mean()), 5),
            "mean_oof_nsd": round(float(grp["nsd"].mean()), 5),
        }

    verify_split_integrity(split_payload, track_cfg=track_cfg)
    return split_payload


def verify_split_integrity(split_payload: Dict[str, Any], track_cfg: Dict[str, Any]) -> None:
    """
    Verifies all zero-leakage partition invariants:
      1. Exact bank sizes (`|B_1| = |B_2| = |B_3| = 5`) and pairwise disjointness.
      2. `{B_1, B_2, B_3, clean_test, train_pool}` are mutually disjoint and partition all FoV IDs.
      3. `train_pool_clean` and `natural_tail` are disjoint and partition `train_pool`.
      4. `clean_cal` and `train_clean_noncal` are disjoint and partition `train_pool_clean`
         (`clean_cal` has zero overlap with `natural_tail`, `memory_banks`, and `clean_test`).
      5. `train_pool_5fold_val_ids` folds are disjoint and partition `train_pool`.
    """
    banks = split_payload["memory_banks"]
    for b_key in ("B_1", "B_2", "B_3"):
        if len(banks[b_key]) != 5:
            raise AssertionError(f"Bank {b_key} size {len(banks[b_key])} != 5")

    top_groups: Dict[str, List[int]] = {
        "B_1": banks["B_1"],
        "B_2": banks["B_2"],
        "B_3": banks["B_3"],
        "clean_test": split_payload["clean_test"],
        "train_pool": split_payload["train_pool"],
    }
    names = list(top_groups.keys())
    for i in range(len(names)):
        s_i = set(top_groups[names[i]])
        if len(s_i) != len(top_groups[names[i]]):
            raise AssertionError(f"Duplicate IDs inside {names[i]}")
        for j in range(i + 1, len(names)):
            inter = s_i.intersection(top_groups[names[j]])
            if inter:
                raise AssertionError(f"Leakage between {names[i]} and {names[j]}: {sorted(inter)}")

    union_ids = sorted(sid for ids in top_groups.values() for sid in ids)
    expected_ids = list(range(int(track_cfg["id_min"]), int(track_cfg["id_max"]) + 1))
    if union_ids != expected_ids:
        raise AssertionError(
            f"Top-level partition union ({len(union_ids)}) != expected FoV range "
            f"{expected_ids[0]}..{expected_ids[-1]} ({len(expected_ids)})"
        )

    s_train = set(split_payload["train_pool"])
    s_train_clean = set(split_payload["train_pool_clean"])
    s_tail = set(split_payload["natural_tail"])
    s_cal = set(split_payload["clean_cal"])
    s_noncal = set(split_payload["train_clean_noncal"])

    if s_train_clean.intersection(s_tail):
        raise AssertionError("Overlap between train_pool_clean and natural_tail!")
    if (s_train_clean | s_tail) != s_train:
        raise AssertionError("train_pool_clean U natural_tail != train_pool!")

    if s_cal.intersection(s_noncal):
        raise AssertionError("Overlap between clean_cal and train_clean_noncal!")
    if (s_cal | s_noncal) != s_train_clean:
        raise AssertionError("clean_cal U train_clean_noncal != train_pool_clean!")
    if s_cal.intersection(s_tail):
        raise AssertionError("clean_cal must NOT contain natural_tail scans!")

    fold_sets = [set(v) for _, v in sorted(split_payload["train_pool_5fold_val_ids"].items())]
    if len(fold_sets) != 5:
        raise AssertionError(f"Expected 5 train_pool folds, got {len(fold_sets)}")
    for i in range(len(fold_sets)):
        for j in range(i + 1, len(fold_sets)):
            if fold_sets[i].intersection(fold_sets[j]):
                raise AssertionError(f"Overlap between train_pool fold_{i} and fold_{j}")
    if set().union(*fold_sets) != s_train:
        raise AssertionError("Union of train_pool_5fold_val_ids != train_pool!")


def load_split_manifest(cfg: Dict[str, Any], track: str) -> Dict[str, Any]:
    """Loads the split JSON from `outputs/splits/` if generated, else falls back to bundled `manifests/`."""
    out_p = Path(cfg["paths"]["splits_dir"]) / f"splits_{track}.json"
    man_p = Path(cfg["paths"]["manifests_dir"]) / f"splits_{track}.json"
    chosen = out_p if out_p.exists() else man_p
    if not chosen.exists():
        raise FileNotFoundError(
            f"Split manifest for track {track} not found at {out_p} or {man_p}. "
            "Run `scripts/01_oof_and_partition.py` first or verify `manifests/`."
        )
    with open(chosen, "r", encoding="utf-8") as f:
        sp = json.load(f)
    verify_split_integrity(sp, track_cfg=cfg["dataset"]["tracks"][track])
    return sp


def save_split_manifest(split_payload: Dict[str, Any], out_json_path: str) -> None:
    Path(out_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(split_payload, f, indent=2)
