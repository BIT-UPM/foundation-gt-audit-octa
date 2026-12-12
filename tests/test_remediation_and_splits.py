"""Unit tests for bundled zero-leakage splits and strictly blind Scenario C/D remediation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from src.data.partitioner import verify_split_integrity
from src.evaluation.remediation import build_blind_triage_table, construct_condition_training_set
from src.utils.config import load_project_config


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("track,expected_counts", [
    ("3M", {"total": 200, "natural_tail": 20, "memory_banks_total": 15, "clean_test": 36, "clean_cal": 50, "train_pool": 149}),
    ("6M", {"total": 300, "natural_tail": 30, "memory_banks_total": 15, "clean_test": 54, "clean_cal": 75, "train_pool": 231}),
])
def test_bundled_splits_zero_leakage(track, expected_counts):
    cfg = load_project_config(str(REPO_ROOT / "configs" / "default.yaml"))
    sp_path = REPO_ROOT / "manifests" / f"splits_{track}.json"
    assert sp_path.exists()
    with open(sp_path, "r", encoding="utf-8") as f:
        sp = json.load(f)

    verify_split_integrity(sp, track_cfg=cfg["dataset"]["tracks"][track])
    for key, val in expected_counts.items():
        assert sp["counts"][key] == val


def test_blind_remediation_scenarios_c_and_d(tmp_path):
    # Create 4 synthetic scans on disk:
    #   ID 1: Clean GT (a_ref=0.95 >= tau_ref=0.85) -> kept in C & D
    #   ID 2: Flagged GT error, confident SAM (a_ref=0.70 < 0.85, s_int_aref=0.92 >= tau_int=0.88) -> drop in C, repair in D
    #   ID 3: Flagged GT error, uncertain SAM (a_ref=0.72 < 0.85, s_int_aref=0.80 < 0.88) -> drop in C & D
    #   ID 4: Flagged GT error, empty SAM consensus -> drop in C & D even if s_int_aref high
    img_arr = np.full((64, 64), 120, dtype=np.uint8)
    fg_mask = np.zeros((64, 64), dtype=np.uint8)
    fg_mask[20:44, 20:44] = 255
    empty_mask = np.zeros((64, 64), dtype=np.uint8)

    rows_man = []
    rows_aud = []
    specs = [
        (1, 0, 0, 0.95, 0.95, fg_mask),
        (2, 1, 0, 0.70, 0.92, fg_mask),
        (3, 1, 0, 0.72, 0.80, fg_mask),
        (4, 0, 1, 0.60, 0.95, empty_mask),
    ]
    for sid, is_corr, is_tail, aref, sint_aref, cons_arr in specs:
        img_p = tmp_path / f"img_{sid}.png"
        orig_p = tmp_path / f"orig_{sid}.png"
        act_p = tmp_path / f"act_{sid}.png"
        cons_p = tmp_path / f"cons_{sid}.png"
        Image.fromarray(img_arr).save(img_p)
        Image.fromarray(fg_mask).save(orig_p)
        Image.fromarray(fg_mask).save(act_p)
        Image.fromarray(cons_arr).save(cons_p)

        rows_man.append({
            "subject_id": sid,
            "track": "3M",
            "fov": "3x3",
            "pathology": "NORMAL",
            "clinical_stratum": "NORMAL",
            "is_corrupted": is_corr,
            "is_natural_tail": is_tail,
            "true_aref_orig": 0.72 if is_corr else 1.0,
            "image_path": str(img_p),
            "orig_mask_path": str(orig_p),
            "active_mask_path": str(act_p),
        })
        rows_aud.append({
            "subject_id": sid,
            "sam2_a_ref": aref,
            "sam2_s_int": sint_aref,
            "sam2_s_int_aref": sint_aref,
            "sam2_c_bar": 0.90,
            "sam2_consensus_mask_path": str(cons_p),
        })

    df_man = pd.DataFrame(rows_man)
    df_aud = pd.DataFrame(rows_aud)

    # Blind triage table must contain zero oracle columns
    blind = build_blind_triage_table(df_man, df_aud, tau_ref=0.85)
    for forbidden in ("is_corrupted", "is_natural_tail", "orig_mask_path", "true_aref_orig"):
        assert forbidden not in blind.columns

    # Scenario C: keeps only ID 1
    items_c, stats_c = construct_condition_training_set(
        condition="C_audited_filtered",
        track="3M",
        df_manifest_full=df_man,
        auditor_scores_df=df_aud,
        tau_ref=0.85,
    )
    assert stats_c["kept_subject_ids"] == [1]
    assert stats_c["n_dropped"] == 3
    assert stats_c["n_replaced"] == 0
    assert len(items_c) == 1

    # Scenario D: keeps ID 1 (original), repairs ID 2 (consensus), discards IDs 3 & 4
    items_d, stats_d = construct_condition_training_set(
        condition="D_repaired",
        track="3M",
        df_manifest_full=df_man,
        auditor_scores_df=df_aud,
        tau_ref=0.85,
        tau_int=0.88,
    )
    assert stats_d["kept_subject_ids"] == [1, 2]
    assert stats_d["replaced_subject_ids"] == [2]
    assert stats_d["discarded_subject_ids"] == [3, 4]
    by_id = {x["subject_id"]: x for x in items_d}
    assert by_id[1]["label"].endswith("act_1.png")
    assert by_id[2]["label"].endswith("cons_2.png")
