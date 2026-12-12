"""
src/corruptions/subtle_corruptor.py
Deterministic 3-operator subtle synthetic FAZ mask corruption benchmark:
  1. Confined strictly to clean non-tail scans (`train_pool_clean`: `129` in 3M, `201` in 6M)
     while calibrating prevalence (`10%`, `20%`, `30%`) relative to total `train_pool`
     (`149` in 3M -> `15/30/45`; `231` in 6M -> `23/46/69`), leaving the returned 10%
     `natural_tail` (`20`/`30`) completely unmodified.
  2. Strict nested subset invariant (`S_10% ⊂ S_20% ⊂ S_30%`) for variance-free dose-response.
  3. Equal 1/3 operator shares (`sector_morph`, `elastic_contour`, `spatial_shift`) bounded in
     composite agreement `A_ref(GT_corrupt, GT_orig) in [0.65, 0.80]`.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import StratifiedShuffleSplit

from src.data.partitioner import verify_split_integrity
from src.metrics.faz_metrics import (
    compute_hd95,
    compute_reference_agreement,
    get_default_nsd_tau_px,
)


CORRUPTION_OPERATORS = ("sector_morph", "elastic_contour", "spatial_shift")


def _signed_distance_field(mask: np.ndarray) -> np.ndarray:
    """Positive inside foreground, negative outside."""
    m = np.asarray(mask) > 0
    return ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)


def _mask_centroid_and_req(mask: np.ndarray) -> Tuple[float, float, float]:
    m = np.asarray(mask) > 0
    ys, xs = np.nonzero(m)
    area = float(len(ys))
    if area <= 0.0:
        raise ValueError("Cannot corrupt an empty GT mask.")
    yc = float(ys.mean())
    xc = float(xs.mean())
    r_eq = float(np.sqrt(area / np.pi))
    return yc, xc, r_eq


def _angular_diff(theta: np.ndarray, theta0: float) -> np.ndarray:
    """Signed shortest angular difference in [-pi, pi]."""
    return (theta - theta0 + np.pi) % (2.0 * np.pi) - np.pi


def _shift_binary_mask_int(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Zero-padded exact integer translation without resampling blur."""
    h, w = mask.shape
    shifted = np.zeros_like(mask, dtype=np.uint8)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return shifted


def _check_spatial_shift_feasible(
    gt_mask: np.ndarray,
    fov: str,
    tau_px: float,
    min_dsc: float = 0.0,
    max_aref: float = 0.80,
) -> bool:
    """Checks whether `gt_mask` admits at least one integer translation meeting `DSC >= min_dsc` and `A_ref <= max_aref`."""
    h, w = gt_mask.shape
    yc, xc, r_eq = _mask_centroid_and_req(gt_mask)
    min_fg = max(20, int(0.50 * gt_mask.sum()))
    max_dist = max(8, int(np.ceil(0.65 * r_eq)) + 3)

    for rad in range(int(max(1.0, tau_px)), max_dist + 1):
        for ang in np.linspace(0.0, 2.0 * np.pi, num=16, endpoint=False):
            dy = int(round(rad * np.sin(ang)))
            dx = int(round(rad * np.cos(ang)))
            if dy == 0 and dx == 0:
                continue
            if not (0.10 * h <= yc + dy <= 0.90 * h and 0.10 * w <= xc + dx <= 0.90 * w):
                continue
            shifted = _shift_binary_mask_int(gt_mask, dy, dx)
            if int(shifted.sum()) < min_fg:
                continue
            ref = compute_reference_agreement(shifted, gt_mask, fov=fov, tau_px=tau_px)
            if ref["dsc"] >= min_dsc and ref["a_ref"] <= max_aref:
                return True
    return False


def _pick_best_candidate(
    candidates: List[Tuple[np.ndarray, float, float, float]],
    tier_lo: float,
    tier_hi: float,
    band_lo: float,
    band_hi: float,
    rng: np.random.Generator,
) -> Optional[Tuple[np.ndarray, float, float, float]]:
    if not candidates:
        return None
    in_tier = [c for c in candidates if tier_lo <= c[1] <= tier_hi]
    pool = in_tier if in_tier else candidates
    arefs = [c[1] for c in pool]
    lo_eff = max(tier_lo if in_tier else band_lo, min(arefs))
    hi_eff = min(tier_hi if in_tier else band_hi, max(arefs))
    target_aref = float(rng.uniform(lo_eff, hi_eff)) if hi_eff > lo_eff + 1e-6 else lo_eff
    return min(pool, key=lambda c: abs(c[1] - target_aref))


def generate_sector_morph(
    gt_mask: np.ndarray,
    rng: np.random.Generator,
    fov: str,
    tau_px: float,
    target_tier: str,
    aref_band: Tuple[float, float] = (0.65, 0.80),
    min_dsc: float = 0.0,
) -> np.ndarray:
    """Cosine-feathered angular-sector SDF boundary offset targeting `A_ref in aref_band`."""
    h, w = gt_mask.shape
    yc, xc, r_eq = _mask_centroid_and_req(gt_mask)
    sdf = _signed_distance_field(gt_mask)
    yy, xx = np.ogrid[:h, :w]
    theta = np.arctan2(yy - yc, xx - xc)

    band_lo, band_hi = float(aref_band[0]), float(aref_band[1])
    mid_aref = 0.5 * (band_lo + band_hi)
    tier_lo, tier_hi = (band_lo, mid_aref - 1e-4) if target_tier == "severe" else (mid_aref, band_hi)
    min_fg = max(20, int(0.50 * gt_mask.sum()))

    span_deg_range = (125.0, 168.0) if target_tier == "severe" else (75.0, 135.0)
    fallback_candidates: List[Tuple[np.ndarray, float, float, float]] = []

    for attempt in range(8):
        theta0 = float(rng.uniform(-np.pi, np.pi))
        deg_lo, deg_hi = span_deg_range if attempt < 5 else (85.0, 168.0)
        half_span = float(rng.uniform(np.deg2rad(deg_lo), np.deg2rad(deg_hi)))
        ang_dist = np.abs(_angular_diff(theta, theta0))
        weight = np.where(
            ang_dist <= half_span,
            0.5 * (1.0 + np.cos(np.pi * ang_dist / half_span)),
            0.0,
        )

        init_sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        cands: List[Tuple[np.ndarray, float, float, float]] = []
        max_amp = max(14.0, 0.95 * r_eq)
        amp_grid = np.unique(np.concatenate([
            np.linspace(max(1.2, 0.7 * tau_px), max(6.5, 2.8 * tau_px), num=28),
            np.linspace(max(6.5, 2.8 * tau_px), max_amp, num=22),
        ]))

        for sign in (init_sign, -init_sign):
            for amp in amp_grid:
                warped = (sdf + sign * float(amp) * weight > 0.0).astype(np.uint8)
                if int(warped.sum()) < min_fg:
                    continue
                ref = compute_reference_agreement(warped, gt_mask, fov=fov, tau_px=tau_px)
                if ref["dsc"] < min_dsc:
                    break
                if band_lo <= ref["a_ref"] <= band_hi:
                    cands.append((warped, ref["a_ref"], ref["dsc"], ref["nsd"]))

        if any(tier_lo <= c[1] <= tier_hi for c in cands):
            picked = _pick_best_candidate(cands, tier_lo, tier_hi, band_lo, band_hi, rng)
            assert picked is not None
            return picked[0]
        fallback_candidates.extend(cands)

    picked = _pick_best_candidate(fallback_candidates, tier_lo, tier_hi, band_lo, band_hi, rng)
    if picked is not None:
        return picked[0]
    raise RuntimeError(f"Failed to synthesize sector_morph in A_ref={aref_band} with DSC>={min_dsc}.")


def generate_elastic_contour(
    gt_mask: np.ndarray,
    rng: np.random.Generator,
    fov: str,
    tau_px: float,
    target_tier: str,
    aref_band: Tuple[float, float] = (0.65, 0.80),
    min_dsc: float = 0.0,
) -> np.ndarray:
    """Multi-harmonic (`k in {2,3,4,5}`) smooth zero-mean angular boundary wave on the SDF."""
    h, w = gt_mask.shape
    yc, xc, r_eq = _mask_centroid_and_req(gt_mask)
    sdf = _signed_distance_field(gt_mask)
    yy, xx = np.ogrid[:h, :w]
    theta = np.arctan2(yy - yc, xx - xc)

    band_lo, band_hi = float(aref_band[0]), float(aref_band[1])
    mid_aref = 0.5 * (band_lo + band_hi)
    tier_lo, tier_hi = (band_lo, mid_aref - 1e-4) if target_tier == "severe" else (mid_aref, band_hi)
    min_fg = max(20, int(0.50 * gt_mask.sum()))

    fallback_candidates: List[Tuple[np.ndarray, float, float, float]] = []
    harmonics = [2, 3, 4, 5]

    for _ in range(8):
        raw_wave = np.zeros((h, w), dtype=np.float64)
        for k in harmonics:
            phase = float(rng.uniform(-np.pi, np.pi))
            weight_k = float(rng.normal(0.0, 1.0 / k))
            raw_wave += weight_k * np.cos(k * theta + phase)
        rms = float(np.sqrt(np.mean(raw_wave ** 2))) + 1e-8
        unit_wave = raw_wave / rms

        cands: List[Tuple[np.ndarray, float, float, float]] = []
        max_amp = max(12.0, 0.75 * r_eq)
        amp_grid = np.unique(np.concatenate([
            np.linspace(max(1.0, 0.6 * tau_px), max(5.5, 2.4 * tau_px), num=28),
            np.linspace(max(5.5, 2.4 * tau_px), max_amp, num=22),
        ]))

        for amp in amp_grid:
            warped = (sdf + float(amp) * unit_wave > 0.0).astype(np.uint8)
            if int(warped.sum()) < min_fg:
                continue
            ref = compute_reference_agreement(warped, gt_mask, fov=fov, tau_px=tau_px)
            if ref["dsc"] < min_dsc:
                break
            if band_lo <= ref["a_ref"] <= band_hi:
                cands.append((warped, ref["a_ref"], ref["dsc"], ref["nsd"]))

        if any(tier_lo <= c[1] <= tier_hi for c in cands):
            picked = _pick_best_candidate(cands, tier_lo, tier_hi, band_lo, band_hi, rng)
            assert picked is not None
            return picked[0]
        fallback_candidates.extend(cands)

    picked = _pick_best_candidate(fallback_candidates, tier_lo, tier_hi, band_lo, band_hi, rng)
    if picked is not None:
        return picked[0]
    raise RuntimeError(f"Failed to synthesize elastic_contour in A_ref={aref_band} with DSC>={min_dsc}.")


def generate_spatial_shift(
    gt_mask: np.ndarray,
    rng: np.random.Generator,
    fov: str,
    tau_px: float,
    target_tier: str,
    aref_band: Tuple[float, float] = (0.65, 0.80),
    min_dsc: float = 0.0,
) -> np.ndarray:
    """Zero-padded integer translation `(dy, dx)` targeting `A_ref in aref_band`."""
    h, w = gt_mask.shape
    yc, xc, r_eq = _mask_centroid_and_req(gt_mask)

    band_lo, band_hi = float(aref_band[0]), float(aref_band[1])
    mid_aref = 0.5 * (band_lo + band_hi)
    tier_lo, tier_hi = (band_lo, mid_aref - 1e-4) if target_tier == "severe" else (mid_aref, band_hi)
    min_fg = max(20, int(0.50 * gt_mask.sum()))

    base_angle = float(rng.uniform(-np.pi, np.pi))
    seen_shifts = set()
    cands: List[Tuple[np.ndarray, float, float, float]] = []
    max_dist = max(10.0, 0.65 * r_eq + 3.0)

    for ang_offset in (0.0, 0.35, -0.35, 0.75, -0.75, 1.25, -1.25, np.pi):
        cur_ang = base_angle + ang_offset
        for dist in np.linspace(max(1.0, 0.8 * tau_px), max_dist, num=45):
            dy = int(round(dist * np.sin(cur_ang)))
            dx = int(round(dist * np.cos(cur_ang)))
            if (dy == 0 and dx == 0) or (dy, dx) in seen_shifts:
                continue
            if not (0.10 * h <= yc + dy <= 0.90 * h):
                dy = -dy
            if not (0.10 * w <= xc + dx <= 0.90 * w):
                dx = -dx
            if (dy, dx) in seen_shifts:
                continue
            seen_shifts.add((dy, dx))

            shifted = _shift_binary_mask_int(gt_mask, dy, dx)
            if int(shifted.sum()) < min_fg:
                continue
            ref = compute_reference_agreement(shifted, gt_mask, fov=fov, tau_px=tau_px)
            if ref["dsc"] >= min_dsc and band_lo <= ref["a_ref"] <= band_hi:
                cands.append((shifted, ref["a_ref"], ref["dsc"], ref["nsd"]))

        if any(tier_lo <= c[1] <= tier_hi for c in cands):
            break

    picked = _pick_best_candidate(cands, tier_lo, tier_hi, band_lo, band_hi, rng)
    if picked is not None:
        return picked[0]
    raise RuntimeError(f"Failed to synthesize spatial_shift in A_ref={aref_band} with DSC>={min_dsc}.")


def _select_nested_non_tail_corrupted_subsets(
    df_train_clean: pd.DataFrame,
    total_train_pool_size: int,
    noise_rates: List[float],
    seed: int,
) -> Dict[float, List[int]]:
    """Selects pathology-stratified nested corrupted ID sets (`S_10% ⊂ S_20% ⊂ S_30%`) strictly from clean scans."""
    rates_sorted = sorted(float(r) for r in noise_rates)
    df_pool = df_train_clean.sort_values("subject_id").reset_index(drop=True).copy()

    selected_so_far: List[int] = []
    out: Dict[float, List[int]] = {}

    for idx, rate in enumerate(rates_sorted):
        target_n = int(round(total_train_pool_size * rate))
        add_n = target_n - len(selected_so_far)
        if add_n > 0:
            rem_df = df_pool[~df_pool["subject_id"].isin(selected_so_far)].reset_index(drop=True)
            if add_n > len(rem_df):
                raise ValueError(f"Cannot sample {add_n} clean scans from remaining {len(rem_df)} scans.")
            strat = rem_df["clinical_stratum"].astype(str).copy()
            while int(strat.value_counts().min()) < 2 and strat.nunique() > 1:
                vc = strat.value_counts()
                smallest = str(vc.index[-1])
                cands = [str(c) for c in vc.index[:-1] if str(c) != "NORMAL"] or [str(vc.index[-2])]
                strat = strat.replace({smallest: cands[-1]})

            if add_n < len(rem_df) and strat.nunique() > 1 and add_n >= strat.nunique():
                sss = StratifiedShuffleSplit(n_splits=1, test_size=add_n, random_state=seed + 100 * (idx + 1))
                _, pick_idx = next(sss.split(rem_df["subject_id"], strat))
                added_ids = rem_df.iloc[pick_idx]["subject_id"].astype(int).tolist()
            else:
                rng = np.random.default_rng(seed + 100 * (idx + 1))
                added_ids = rng.choice(rem_df["subject_id"].to_numpy(), size=add_n, replace=False).astype(int).tolist()
            selected_so_far.extend(sorted(added_ids))

        out[rate] = list(selected_so_far)

    return out


def _assign_balanced_operators_and_tiers(
    nested_sets: Dict[float, List[int]],
    orig_masks_by_id: Dict[int, np.ndarray],
    fov: str,
    tau_px: float,
    min_dsc: float,
    max_aref: float,
    seed: int,
) -> Dict[int, Tuple[str, str]]:
    """Assigns `(operator, target_tier)` keeping exact 1/3 operator balance across all noise rates."""
    rng = np.random.default_rng(seed + 777)
    rates_sorted = sorted(nested_sets.keys())
    assigned: Dict[int, Tuple[str, str]] = {}
    cum_op_counts = {op: 0 for op in CORRUPTION_OPERATORS}
    cum_tier_counts = {"severe": 0, "moderate": 0}

    prev_set = set()
    for rate in rates_sorted:
        cur_list = nested_sets[rate]
        slice_ids = [sid for sid in cur_list if sid not in prev_set]
        prev_set = set(cur_list)
        if not slice_ids:
            continue

        shift_ok = {
            sid: _check_spatial_shift_feasible(
                orig_masks_by_id[sid], fov=fov, tau_px=tau_px, min_dsc=min_dsc, max_aref=max_aref
            )
            for sid in slice_ids
        }

        total_after = len(prev_set)
        base_q = total_after // 3
        rem_q = total_after % 3
        desired_cum = {
            op: base_q + (1 if idx < rem_q else 0)
            for idx, op in enumerate(CORRUPTION_OPERATORS)
        }
        need_shift = max(0, desired_cum["spatial_shift"] - cum_op_counts["spatial_shift"])
        need_sector = max(0, desired_cum["sector_morph"] - cum_op_counts["sector_morph"])
        need_elastic = max(0, len(slice_ids) - need_shift - need_sector)

        feasible_shift_ids = [sid for sid in slice_ids if shift_ok[sid]]
        if len(feasible_shift_ids) < need_shift:
            raise RuntimeError(
                f"{fov} rate={rate}: only {len(feasible_shift_ids)}/{len(slice_ids)} scans feasible for spatial_shift "
                f"(needed {need_shift})."
            )

        perm_shift = rng.permutation(feasible_shift_ids).tolist()
        chosen_shift = set(int(x) for x in perm_shift[:need_shift])
        rem_slice = [sid for sid in slice_ids if sid not in chosen_shift]
        perm_rem = rng.permutation(rem_slice).tolist()
        chosen_sector = set(int(x) for x in perm_rem[:need_sector])
        chosen_elastic = set(int(x) for x in perm_rem[need_sector : need_sector + need_elastic])

        for sid in slice_ids:
            if sid in chosen_shift:
                op = "spatial_shift"
            elif sid in chosen_sector:
                op = "sector_morph"
            elif sid in chosen_elastic:
                op = "elastic_contour"
            else:
                op = min(CORRUPTION_OPERATORS, key=lambda k: cum_op_counts[k])

            tier = "severe" if cum_tier_counts["severe"] <= cum_tier_counts["moderate"] else "moderate"
            assigned[sid] = (op, tier)
            cum_op_counts[op] += 1
            cum_tier_counts[tier] += 1

    return assigned


def generate_corruptions_for_track(
    track: str,
    split_payload: Dict[str, Any],
    df_meta_track: pd.DataFrame,
    cfg: Dict[str, Any],
    corruptions_dir: Path,
) -> Dict[str, Any]:
    """Generates subtle nested `10%, 20%, 30%` corrupted masks and manifests for one FoV (`3M` or `6M`)."""
    track_cfg = cfg["dataset"]["tracks"][track]
    verify_split_integrity(split_payload, track_cfg=track_cfg)

    corr_cfg = cfg["corruptions"]
    eff_tau = float(cfg.get("reference_metric", {}).get("nsd_tau_px", {}).get(track, get_default_nsd_tau_px(track)))
    seed = int(cfg["experiment"].get("seed", 42)) + (3000 if track == "3M" else 6000)
    rates = [float(r) for r in corr_cfg["noise_rates"]]
    aref_band = (float(corr_cfg["target_aref_band"][0]), float(corr_cfg["target_aref_band"][1]))
    min_dsc = float(corr_cfg.get("min_dsc", 0.0))

    train_ids = sorted(int(x) for x in split_payload["train_pool"])
    train_clean_ids = sorted(int(x) for x in split_payload["train_pool_clean"])
    natural_tail_ids = set(int(x) for x in split_payload["natural_tail"])
    subset_origin_map: Dict[int, str] = {
        int(k): str(v) for k, v in split_payload["train_subset_origin"].items()
    }

    forbidden_external_ids = set(
        split_payload["clean_test"]
        + split_payload["memory_banks"]["B_1"]
        + split_payload["memory_banks"]["B_2"]
        + split_payload["memory_banks"]["B_3"]
    )
    if set(train_ids).intersection(forbidden_external_ids):
        raise AssertionError(f"{track}: train_pool overlaps isolated clean_test or memory_banks!")

    df_train_all = df_meta_track[df_meta_track["subject_id"].isin(train_ids)].sort_values("subject_id").reset_index(drop=True)
    df_train_clean = df_meta_track[df_meta_track["subject_id"].isin(train_clean_ids)].sort_values("subject_id").reset_index(drop=True)
    meta_by_id = {int(r["subject_id"]): r for _, r in df_train_all.iterrows()}

    orig_masks_by_id: Dict[int, np.ndarray] = {}
    for sid in train_ids:
        r = meta_by_id[sid]
        orig_masks_by_id[sid] = (np.array(Image.open(r["mask_path"])) > 0).astype(np.uint8)

    nested_sets = _select_nested_non_tail_corrupted_subsets(
        df_train_clean=df_train_clean,
        total_train_pool_size=len(train_ids),
        noise_rates=rates,
        seed=seed,
    )
    max_rate = max(rates)
    all_target_corrupt_ids = nested_sets[max_rate]

    if set(all_target_corrupt_ids).intersection(natural_tail_ids):
        raise AssertionError(f"{track}: synthetic corruption selected a natural_tail scan!")
    if set(all_target_corrupt_ids).intersection(forbidden_external_ids):
        raise AssertionError(f"{track}: synthetic corruption selected a test/bank scan!")

    op_and_tier_by_sid = _assign_balanced_operators_and_tiers(
        nested_sets=nested_sets,
        orig_masks_by_id=orig_masks_by_id,
        fov=track,
        tau_px=eff_tau,
        min_dsc=min_dsc,
        max_aref=aref_band[1],
        seed=seed,
    )

    precomputed_corruptions: Dict[int, Dict[str, Any]] = {}
    for order_idx, sid in enumerate(all_target_corrupt_ids):
        sub_rng = np.random.default_rng(seed + sid * 17 + order_idx)
        gt_orig = orig_masks_by_id[sid]
        _, _, r_eq = _mask_centroid_and_req(gt_orig)
        op_name, target_tier = op_and_tier_by_sid[sid]

        if op_name == "sector_morph":
            corrupt_mask = generate_sector_morph(
                gt_orig, rng=sub_rng, fov=track, tau_px=eff_tau,
                target_tier=target_tier, aref_band=aref_band, min_dsc=min_dsc,
            )
        elif op_name == "elastic_contour":
            corrupt_mask = generate_elastic_contour(
                gt_orig, rng=sub_rng, fov=track, tau_px=eff_tau,
                target_tier=target_tier, aref_band=aref_band, min_dsc=min_dsc,
            )
        elif op_name == "spatial_shift":
            corrupt_mask = generate_spatial_shift(
                gt_orig, rng=sub_rng, fov=track, tau_px=eff_tau,
                target_tier=target_tier, aref_band=aref_band, min_dsc=min_dsc,
            )
        else:
            raise ValueError(f"Unsupported corruption operator: {op_name}")

        ref_m = compute_reference_agreement(corrupt_mask, gt_orig, fov=track, tau_px=eff_tau)
        aref_val = float(ref_m["a_ref"])
        dsc_val = float(ref_m["dsc"])
        nsd_val = float(ref_m["nsd"])
        hd95_px = compute_hd95(corrupt_mask, gt_orig, spacing=None)

        if dsc_val < min_dsc - 1e-9:
            raise AssertionError(f"{track} ID {sid} ({op_name}): DSC={dsc_val:.4f} < min_dsc {min_dsc}")
        if not (aref_band[0] - 1e-9 <= aref_val <= aref_band[1] + 1e-9):
            raise AssertionError(f"{track} ID {sid} ({op_name}): A_ref={aref_val:.4f} outside {aref_band}")

        mid_aref = 0.5 * (aref_band[0] + aref_band[1])
        realized_tier = "severe" if aref_val < mid_aref else "moderate"

        precomputed_corruptions[sid] = {
            "mask": corrupt_mask,
            "corruption_operator": op_name,
            "target_tier": target_tier,
            "severity_tier": realized_tier,
            "true_aref_orig": aref_val,
            "true_dsc_orig": dsc_val,
            "true_nsd_orig": nsd_val,
            "true_hd95_px_orig": float(hd95_px),
            "corrupt_area_px": int(corrupt_mask.sum()),
            "equiv_radius_px": float(r_eq),
        }

    corruptions_dir.mkdir(parents=True, exist_ok=True)
    manifests_by_rate: Dict[str, pd.DataFrame] = {}
    manifest_paths: Dict[str, str] = {}
    rate_summaries: Dict[str, Dict[str, Any]] = {}

    for rate in sorted(rates):
        pct = int(round(rate * 100))
        rate_key = f"{pct}pct"
        active_corrupt_set = set(nested_sets[rate])

        masks_out_dir = corruptions_dir / f"{track}_{pct}" / "masks"
        masks_out_dir.mkdir(parents=True, exist_ok=True)

        rows: List[Dict[str, Any]] = []
        for sid in train_ids:
            r = meta_by_id[sid]
            gt_orig = orig_masks_by_id[sid]
            orig_area = int(gt_orig.sum())
            _, _, r_eq = _mask_centroid_and_req(gt_orig)
            origin = subset_origin_map[sid]
            is_tail = int(origin == "natural_tail")

            if sid in active_corrupt_set:
                info = precomputed_corruptions[sid]
                out_mask_path = masks_out_dir / f"{sid}.png"
                Image.fromarray((info["mask"] * 255).astype(np.uint8)).save(out_mask_path)
                rows.append({
                    "subject_id": sid,
                    "track": track,
                    "fov": track_cfg["fov_label"],
                    "pathology": str(r["disease"]),
                    "clinical_stratum": str(r["clinical_stratum"]),
                    "subset_origin": origin,
                    "is_natural_tail": is_tail,
                    "noise_rate": float(rate),
                    "is_corrupted": 1,
                    "corruption_type": "gt_error",
                    "corruption_subtype": info["corruption_operator"],
                    "corruption_operator": info["corruption_operator"],
                    "severity_tier": info["severity_tier"],
                    "orig_area_px": orig_area,
                    "corrupt_area_px": info["corrupt_area_px"],
                    "equiv_radius_px": round(info["equiv_radius_px"], 4),
                    "true_aref_orig": round(info["true_aref_orig"], 6),
                    "true_dsc_orig": round(info["true_dsc_orig"], 6),
                    "true_nsd_orig": round(info["true_nsd_orig"], 6),
                    "nsd_tau_px": float(eff_tau),
                    "true_hd95_px_orig": round(info["true_hd95_px_orig"], 4),
                    "image_path": str(r["image_path"]),
                    "orig_mask_path": str(r["mask_path"]),
                    "corrupt_mask_path": str(out_mask_path),
                    "active_mask_path": str(out_mask_path),
                })
            else:
                rows.append({
                    "subject_id": sid,
                    "track": track,
                    "fov": track_cfg["fov_label"],
                    "pathology": str(r["disease"]),
                    "clinical_stratum": str(r["clinical_stratum"]),
                    "subset_origin": origin,
                    "is_natural_tail": is_tail,
                    "noise_rate": float(rate),
                    "is_corrupted": 0,
                    "corruption_type": "clean",
                    "corruption_subtype": "clean",
                    "corruption_operator": "clean",
                    "severity_tier": "clean",
                    "orig_area_px": orig_area,
                    "corrupt_area_px": orig_area,
                    "equiv_radius_px": round(float(r_eq), 4),
                    "true_aref_orig": 1.0,
                    "true_dsc_orig": 1.0,
                    "true_nsd_orig": 1.0,
                    "nsd_tau_px": float(eff_tau),
                    "true_hd95_px_orig": 0.0,
                    "image_path": str(r["image_path"]),
                    "orig_mask_path": str(r["mask_path"]),
                    "corrupt_mask_path": "",
                    "active_mask_path": str(r["mask_path"]),
                })

        df_man = pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)
        man_csv = corruptions_dir / f"corruption_manifest_{track}_{pct}.csv"
        df_man.to_csv(man_csv, index=False)
        manifests_by_rate[rate_key] = df_man
        manifest_paths[rate_key] = str(man_csv)

        corr_df = df_man[df_man["is_corrupted"] == 1]
        op_counts = {op: int((corr_df["corruption_operator"] == op).sum()) for op in CORRUPTION_OPERATORS}
        tier_counts = {
            "moderate": int((corr_df["severity_tier"] == "moderate").sum()),
            "severe": int((corr_df["severity_tier"] == "severe").sum()),
        }
        rate_summaries[rate_key] = {
            "noise_rate": float(rate),
            "actual_rate": round(float(len(corr_df) / len(df_man)), 5),
            "total": int(len(df_man)),
            "uncorrupted_count": int((df_man["is_corrupted"] == 0).sum()),
            "natural_tail_unmodified_count": int(((df_man["is_corrupted"] == 0) & (df_man["is_natural_tail"] == 1)).sum()),
            "corrupted_count": int(len(corr_df)),
            "operator_counts": op_counts,
            "severity_tier_counts": tier_counts,
            "aref_mean": float(corr_df["true_aref_orig"].mean()),
            "aref_min": float(corr_df["true_aref_orig"].min()),
            "aref_max": float(corr_df["true_aref_orig"].max()),
            "dsc_mean": float(corr_df["true_dsc_orig"].mean()),
            "nsd_mean": float(corr_df["true_nsd_orig"].mean()),
            "hd95_px_mean": float(corr_df["true_hd95_px_orig"].mean()),
            "manifest_csv": str(man_csv),
        }

    s10 = set(manifests_by_rate["10pct"].loc[manifests_by_rate["10pct"]["is_corrupted"] == 1, "subject_id"].tolist())
    s20 = set(manifests_by_rate["20pct"].loc[manifests_by_rate["20pct"]["is_corrupted"] == 1, "subject_id"].tolist())
    s30 = set(manifests_by_rate["30pct"].loc[manifests_by_rate["30pct"]["is_corrupted"] == 1, "subject_id"].tolist())
    if not (s10.issubset(s20) and s20.issubset(s30)):
        raise AssertionError(f"{track}: nested subset invariant S_10 ⊂ S_20 ⊂ S_30 violated!")

    summary_payload = {
        "schema_version": "1.0",
        "track": track,
        "fov": track_cfg["fov_label"],
        "seed": seed,
        "nsd_tau_px": eff_tau,
        "train_pool_size": int(len(train_ids)),
        "train_pool_clean_size": int(len(train_clean_ids)),
        "natural_tail_size": int(len(natural_tail_ids)),
        "operators": list(CORRUPTION_OPERATORS),
        "target_aref_band": list(aref_band),
        "min_dsc": min_dsc,
        "nested_subsets_verified": True,
        "zero_natural_tail_corrupted_verified": True,
        "rates": rate_summaries,
    }
    with open(corruptions_dir / f"corruption_summary_{track}.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return {
        "track": track,
        "summary": summary_payload,
        "manifests_by_rate": manifests_by_rate,
        "manifest_paths": manifest_paths,
    }
