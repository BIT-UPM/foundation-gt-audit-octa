"""Unit tests for the 3-operator subtle corruption generator and bundled corruption manifests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.corruptions.subtle_corruptor import (
    CORRUPTION_OPERATORS,
    generate_elastic_contour,
    generate_sector_morph,
    generate_spatial_shift,
)
from src.metrics.faz_metrics import compute_reference_agreement


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS_DIR = REPO_ROOT / "manifests"


def _synthetic_faz(hw=(304, 304), radius=32) -> np.ndarray:
    yy, xx = np.ogrid[: hw[0], : hw[1]]
    cy, cx = hw[0] // 2, hw[1] // 2
    return (((yy - cy) / (1.05 * radius)) ** 2 + ((xx - cx) / (0.95 * radius)) ** 2 <= 1.0).astype(np.uint8)


@pytest.mark.parametrize("fov,hw,tau_px", [("3M", (304, 304), 2.0), ("6M", (400, 400), 3.0)])
@pytest.mark.parametrize("op_name,fn", [
    ("sector_morph", generate_sector_morph),
    ("elastic_contour", generate_elastic_contour),
    ("spatial_shift", generate_spatial_shift),
])
def test_subtle_corruption_operators_respect_aref_band(fov, hw, tau_px, op_name, fn):
    gt = _synthetic_faz(hw=hw, radius=32 if fov == "3M" else 26)
    rng = np.random.default_rng(42)
    corrupted = fn(
        gt_mask=gt,
        rng=rng,
        fov=fov,
        tau_px=tau_px,
        target_tier="moderate",
        aref_band=(0.65, 0.80),
        min_dsc=0.0,
    )
    assert corrupted.shape == gt.shape
    assert set(np.unique(corrupted)).issubset({0, 1})
    ref = compute_reference_agreement(corrupted, gt, fov=fov, tau_px=tau_px)
    assert 0.65 - 1e-6 <= ref["a_ref"] <= 0.80 + 1e-6


@pytest.mark.parametrize("track,expected_pool,expected_counts", [
    ("3M", 149, {10: 15, 20: 30, 30: 45}),
    ("6M", 231, {10: 23, 20: 46, 30: 69}),
])
def test_bundled_corruption_manifests_invariants(track, expected_pool, expected_counts):
    corrupted_sets = {}
    for pct, exp_n in expected_counts.items():
        csv_p = MANIFESTS_DIR / f"corruptions_{track}_{pct}.csv"
        assert csv_p.exists(), f"Missing bundled manifest {csv_p}"
        df = pd.read_csv(csv_p)
        assert len(df) == expected_pool

        # Zero absolute path leakage in bundled CSVs
        for col in ("image_path", "orig_mask_path", "corrupt_mask_path", "active_mask_path"):
            assert col not in df.columns

        corr = df[df["is_corrupted"] == 1]
        assert len(corr) == exp_n
        # Natural tail is never synthetically corrupted
        assert int(((df["is_corrupted"] == 1) & (df["is_natural_tail"] == 1)).sum()) == 0
        # All corrupted samples lie within [0.65, 0.80] A_ref
        assert (corr["true_aref_orig"] >= 0.65 - 1e-5).all()
        assert (corr["true_aref_orig"] <= 0.80 + 1e-5).all()
        # Balanced 1/3 operator counts (within +/- 1)
        counts = [int((corr["corruption_operator"] == op).sum()) for op in CORRUPTION_OPERATORS]
        assert max(counts) - min(counts) <= 1
        corrupted_sets[pct] = set(corr["subject_id"].astype(int).tolist())

    # Strict nesting S_10% ⊂ S_20% ⊂ S_30%
    assert corrupted_sets[10].issubset(corrupted_sets[20])
    assert corrupted_sets[20].issubset(corrupted_sets[30])
