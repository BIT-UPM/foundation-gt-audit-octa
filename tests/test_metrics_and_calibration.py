"""Unit tests for composite surface-overlap agreement, Lower-Tail MAD calibration, and triage."""

import numpy as np
import pytest

from src.metrics.faz_metrics import (
    calibrate_internal_aref_threshold,
    calibrate_single_aref_threshold,
    classify_binary_triage,
    compute_binary_dsc,
    compute_dual_axis_audit_metrics,
    compute_hd95,
    compute_lower_mad,
    compute_nsd,
    compute_reference_agreement,
)


def _disk_mask(hw=(128, 128), center=(64, 64), radius=24) -> np.ndarray:
    yy, xx = np.ogrid[: hw[0], : hw[1]]
    return (((yy - center[0]) ** 2 + (xx - center[1]) ** 2) <= radius ** 2).astype(np.uint8)


def test_identical_and_empty_masks():
    m = _disk_mask()
    empty = np.zeros_like(m)

    assert compute_binary_dsc(m, m) == pytest.approx(1.0)
    assert compute_nsd(m, m, tau_px=2.0) == pytest.approx(1.0)
    ref = compute_reference_agreement(m, m, fov="3M")
    assert ref["a_ref"] == pytest.approx(1.0)
    assert compute_hd95(m, m) == pytest.approx(0.0)

    # Empty predictions must not yield spurious agreement = 1.0 during auditing
    assert compute_binary_dsc(empty, empty, empty_value=0.0) == 0.0
    assert compute_binary_dsc(m, empty) == 0.0
    assert compute_nsd(m, empty, tau_px=2.0) == 0.0
    assert compute_hd95(m, empty) == float("inf")


def test_nsd_sensitivity_to_rigid_shift():
    gt = _disk_mask(hw=(304, 304), center=(152, 152), radius=30)
    shift_small = _disk_mask(hw=(304, 304), center=(152, 154), radius=30)  # 2 px shift <= tau=2
    shift_med = _disk_mask(hw=(304, 304), center=(152, 157), radius=30)    # 5 px shift > tau=2

    ref_small = compute_reference_agreement(shift_small, gt, fov="3M", tau_px=2.0)
    ref_med = compute_reference_agreement(shift_med, gt, fov="3M", tau_px=2.0)

    assert ref_small["nsd"] > ref_med["nsd"]
    assert ref_small["a_ref"] > ref_med["a_ref"]
    # NSD penalizes the 5-px boundary shift much more sharply than Dice alone
    assert (ref_med["dsc"] - ref_med["nsd"]) > 0.25


def test_dual_axis_majority_vote_consensus():
    m1 = _disk_mask(center=(64, 64), radius=24)
    m2 = _disk_mask(center=(64, 64), radius=24)
    m3 = _disk_mask(center=(64, 72), radius=24)

    res = compute_dual_axis_audit_metrics(
        gt_mask=m1,
        bank_masks=[m1, m2, m3],
        bank_ious=[0.95, 0.94, 0.88],
        fov="3M",
    )
    # Majority vote (>= 2/3) matches m1 == m2 exactly
    assert np.array_equal(res["consensus_mask"], m1)
    assert res["a_ref"] == pytest.approx(1.0)
    assert 0.0 < res["s_int_aref"] < 1.0
    assert res["c_bar"] == pytest.approx((0.95 + 0.94 + 0.88) / 3.0)


def test_lower_mad_and_binary_triage():
    vals = np.array([0.80, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98])
    med, mad_minus = compute_lower_mad(vals)
    assert med == pytest.approx(0.94)
    # Lower half <= 0.94: [0.80, 0.88, 0.90, 0.92, 0.94] -> deviations [0.14, 0.06, 0.04, 0.02, 0.00] -> median 0.04
    assert mad_minus == pytest.approx(0.04)

    th = calibrate_single_aref_threshold(vals, vals, vals, vals, vals, k=3.0)
    assert th["tau_ref"] == pytest.approx(0.94 - 3.0 * 0.04)

    th_int = calibrate_internal_aref_threshold(vals, k_int=2.0)
    assert th_int["tau_int"] == pytest.approx(0.94 - 2.0 * 0.04)

    assert classify_binary_triage(0.90, th["tau_ref"], consensus_nonempty=True)[0] == 0
    assert classify_binary_triage(0.75, th["tau_ref"], consensus_nonempty=True)[0] == 1
    assert classify_binary_triage(0.99, th["tau_ref"], consensus_nonempty=False)[0] == 1
