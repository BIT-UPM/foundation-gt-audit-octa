"""
src/metrics/faz_metrics.py
Standardized native-resolution auditing metrics following Metrics Reloaded:
  - Binary Dice Similarity Coefficient (`DSC`)
  - Normalized Surface Distance (`NSD_tau`, `tau = 2.0 px` for 3M, `tau = 3.0 px` for 6M)
  - Composite Reference Agreement (`A_ref = 0.5 * DSC + 0.5 * NSD_tau`)
  - Symmetric 95th-percentile Hausdorff Distance (`HD95`)
  - Clinical FAZ biomarkers (Area in mm^2, Circularity)
  - Unscaled Lower-Tail MAD calibration (`tau_ref(k)` and `tau_int(k_int)`)
  - Binary auditing triage (`0: Clean GT` vs `1: GT Error`)
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from skimage.measure import perimeter_crofton


FOV_SPECS: Dict[str, Dict[str, Any]] = {
    "3M": {"extent_mm": (3.0, 3.0), "native_hw": (304, 304), "nsd_tau_px": 2.0},
    "6M": {"extent_mm": (6.0, 6.0), "native_hw": (400, 400), "nsd_tau_px": 3.0},
    "3x3": {"extent_mm": (3.0, 3.0), "native_hw": (304, 304), "nsd_tau_px": 2.0},
    "6x6": {"extent_mm": (6.0, 6.0), "native_hw": (400, 400), "nsd_tau_px": 3.0},
}

BINARY_TRIAGE_NAMES: Dict[int, str] = {
    0: "Clean GT",
    1: "GT Error",
}


def get_native_spacing_mm(fov: str, hw: Optional[Tuple[int, int]] = None) -> Tuple[float, float]:
    """Returns physical pixel spacing (dy_mm, dx_mm) at the given spatial resolution."""
    if fov not in FOV_SPECS:
        raise ValueError(f"Unsupported FoV '{fov}'. Expected one of {list(FOV_SPECS.keys())}.")
    ext_h, ext_w = FOV_SPECS[fov]["extent_mm"]
    h, w = hw if hw is not None else FOV_SPECS[fov]["native_hw"]
    return (ext_h / float(h), ext_w / float(w))


def get_default_nsd_tau_px(fov: str) -> float:
    """Returns default FoV-specific NSD boundary tolerance in native pixels (`2.0` for 3M, `3.0` for 6M)."""
    if fov not in FOV_SPECS:
        raise ValueError(f"Unsupported FoV '{fov}'. Expected one of {list(FOV_SPECS.keys())}.")
    return float(FOV_SPECS[fov]["nsd_tau_px"])


def compute_binary_dsc(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    empty_value: float = 0.0,
) -> float:
    """
    Computes binary Dice Similarity Coefficient.
    For GT auditing, `empty_value=0.0` ensures empty predictions never yield spurious DSC=1.0.
    """
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    sum_a = int(a.sum())
    sum_b = int(b.sum())
    if sum_a == 0 and sum_b == 0:
        return float(empty_value)
    if sum_a == 0 or sum_b == 0:
        return 0.0
    inter = int(np.logical_and(a, b).sum())
    return float((2.0 * inter) / (sum_a + sum_b))


def _extract_surface_mask(mask: np.ndarray) -> np.ndarray:
    """Extracts 1-pixel boundary pixels of a 2D binary mask using 4-connected erosion."""
    m = np.asarray(mask) > 0
    if not m.any():
        return m
    eroded = ndimage.binary_erosion(m, border_value=0)
    surface = np.logical_xor(m, eroded)
    return surface if surface.any() else m


def compute_nsd(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    tau_px: float,
    spacing: Optional[Tuple[float, float]] = None,
    empty_value: float = 0.0,
) -> float:
    """
    Computes Normalized Surface Distance (`NSD_tau` in `[0, 1]`):
    fraction of symmetric boundary pixels of `mask_a` and `mask_b` within tolerance `tau_px`.
    """
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    if not a.any() and not b.any():
        return float(empty_value)
    if not a.any() or not b.any():
        return 0.0

    surf_a = _extract_surface_mask(a)
    surf_b = _extract_surface_mask(b)

    dt_to_b = ndimage.distance_transform_edt(~surf_b, sampling=spacing)
    dt_to_a = ndimage.distance_transform_edt(~surf_a, sampling=spacing)

    dists_ab = dt_to_b[surf_a]
    dists_ba = dt_to_a[surf_b]
    within = int((dists_ab <= float(tau_px) + 1e-9).sum()) + int((dists_ba <= float(tau_px) + 1e-9).sum())
    total = int(dists_ab.size + dists_ba.size)
    return float(within / total) if total > 0 else float(empty_value)


def compute_reference_agreement(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    fov: str = "3M",
    tau_px: Optional[float] = None,
    dsc_weight: float = 0.5,
    nsd_weight: float = 0.5,
    empty_value: float = 0.0,
) -> Dict[str, float]:
    """
    Computes composite reference agreement:
      `A_ref(M_a, M_b) = dsc_weight * DSC(M_a, M_b) + nsd_weight * NSD_tau(M_a, M_b)` in `[0, 1]`.
    """
    eff_tau = float(tau_px) if tau_px is not None else get_default_nsd_tau_px(fov)
    dsc = compute_binary_dsc(mask_a, mask_b, empty_value=empty_value)
    nsd = compute_nsd(mask_a, mask_b, tau_px=eff_tau, spacing=None, empty_value=empty_value)
    a_ref = float(dsc_weight * dsc + nsd_weight * nsd)
    return {
        "dsc": float(dsc),
        "nsd": float(nsd),
        "a_ref": a_ref,
        "nsd_tau_px": eff_tau,
    }


def compute_hd95(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    spacing: Optional[Tuple[float, float]] = None,
) -> float:
    """Computes symmetric 95th-percentile Hausdorff Distance (`np.inf` if either mask is empty)."""
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    if not a.any() or not b.any():
        return float("inf")

    surf_a = _extract_surface_mask(a)
    surf_b = _extract_surface_mask(b)

    dt_to_b = ndimage.distance_transform_edt(~surf_b, sampling=spacing)
    dt_to_a = ndimage.distance_transform_edt(~surf_a, sampling=spacing)

    dists_ab = dt_to_b[surf_a]
    dists_ba = dt_to_a[surf_b]
    all_dists = np.concatenate([dists_ab, dists_ba])
    return float(np.percentile(all_dists, 95))


def extract_largest_filled_component(mask: np.ndarray) -> np.ndarray:
    """Extracts the largest 8-connected component and fills internal micro-holes."""
    m = np.asarray(mask) > 0
    if not m.any():
        return m
    structure = np.ones((3, 3), dtype=np.int32)
    labeled, n_comp = ndimage.label(m, structure=structure)
    if n_comp > 1:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        largest_lbl = int(np.argmax(counts))
        m = labeled == largest_lbl
    return ndimage.binary_fill_holes(m)


def compute_faz_circularity(mask: np.ndarray) -> float:
    """Computes standardized FAZ Circularity = 4 * pi * Area / Perimeter^2 in [0, 1]."""
    clean_m = extract_largest_filled_component(mask)
    area_px = float(clean_m.sum())
    if area_px <= 0.0:
        return 0.0
    padded = np.pad(clean_m.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)
    perim_px = float(perimeter_crofton(padded, directions=4))
    if perim_px <= 1e-8:
        return 0.0
    circ = (4.0 * np.pi * area_px) / (perim_px ** 2)
    return float(np.clip(circ, 0.0, 1.0))


def compute_clinical_faz_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    fov: str,
    nsd_tau_px: Optional[float] = None,
) -> Dict[str, float]:
    """
    Computes native-resolution segmentation & FAZ biomarker metrics:
    `a_ref`, `dsc`, `nsd`, `hd95_px`, `hd95_mm`, `FAZ Area (mm^2) & MAE`, and `FAZ Circularity & MAE`.
    """
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    spacing_mm = get_native_spacing_mm(fov, hw=gt.shape)
    px_area_mm2 = spacing_mm[0] * spacing_mm[1]
    both_empty = (not pred.any() and not gt.any())
    emp_v = 1.0 if both_empty else 0.0

    ref = compute_reference_agreement(pred, gt, fov=fov, tau_px=nsd_tau_px, empty_value=emp_v)
    hd95_px = compute_hd95(pred, gt, spacing=None)
    hd95_mm = compute_hd95(pred, gt, spacing=spacing_mm)

    pred_area_mm2 = float(pred.sum()) * px_area_mm2
    gt_area_mm2 = float(gt.sum()) * px_area_mm2
    area_abs_err_mm2 = abs(pred_area_mm2 - gt_area_mm2)

    pred_circ = compute_faz_circularity(pred)
    gt_circ = compute_faz_circularity(gt)
    circ_abs_err = abs(pred_circ - gt_circ)

    return {
        "a_ref": ref["a_ref"],
        "dsc": ref["dsc"],
        "nsd": ref["nsd"],
        "hd95_px": hd95_px,
        "hd95_mm": hd95_mm,
        "pred_area_mm2": pred_area_mm2,
        "gt_area_mm2": gt_area_mm2,
        "area_mae_mm2": area_abs_err_mm2,
        "pred_circularity": pred_circ,
        "gt_circularity": gt_circ,
        "circularity_mae": circ_abs_err,
    }


def compute_dual_axis_audit_metrics(
    gt_mask: np.ndarray,
    bank_masks: List[np.ndarray],
    bank_ious: List[float],
    consensus_min_votes: int = 2,
    fov: str = "3M",
    nsd_tau_px: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Computes multi-bank external (`A_ref`, `DSC`, `NSD_tau`, `HD95`) and internal
    (`S_int` pairwise Dice, `S_int_aref` pairwise composite `A_ref`, mean predicted IoU `c_bar`)
    auditing metrics from M=3 bank predictions.
    """
    if len(bank_masks) != 3 or len(bank_ious) != 3:
        raise ValueError(f"Expected M=3 bank predictions, got {len(bank_masks)} masks and {len(bank_ious)} IoUs.")

    stacked = np.stack([(np.asarray(m) > 0).astype(np.uint8) for m in bank_masks], axis=0)
    consensus_mask = (stacked.sum(axis=0) >= consensus_min_votes).astype(np.uint8)

    gt_bin = (np.asarray(gt_mask) > 0).astype(np.uint8)
    eff_tau = float(nsd_tau_px) if nsd_tau_px is not None else get_default_nsd_tau_px(fov)

    a_ext = compute_binary_dsc(gt_bin, consensus_mask, empty_value=0.0)
    a_nsd = compute_nsd(gt_bin, consensus_mask, tau_px=eff_tau, empty_value=0.0)
    a_ref = float(0.5 * a_ext + 0.5 * a_nsd)
    d_hd95 = compute_hd95(gt_bin, consensus_mask, spacing=None)

    pair_dscs = [
        compute_binary_dsc(stacked[0], stacked[1], empty_value=0.0),
        compute_binary_dsc(stacked[0], stacked[2], empty_value=0.0),
        compute_binary_dsc(stacked[1], stacked[2], empty_value=0.0),
    ]
    pair_arefs = [
        compute_reference_agreement(stacked[0], stacked[1], fov=fov, tau_px=eff_tau, empty_value=0.0)["a_ref"],
        compute_reference_agreement(stacked[0], stacked[2], fov=fov, tau_px=eff_tau, empty_value=0.0)["a_ref"],
        compute_reference_agreement(stacked[1], stacked[2], fov=fov, tau_px=eff_tau, empty_value=0.0)["a_ref"],
    ]
    s_int = float(np.mean(pair_dscs))
    s_int_aref = float(np.mean(pair_arefs))
    c_bar = float(np.mean([float(c) for c in bank_ious]))

    return {
        "consensus_mask": consensus_mask,
        "a_ref": a_ref,
        "a_ext": a_ext,
        "a_nsd": a_nsd,
        "nsd_tau_px": eff_tau,
        "d_hd95": d_hd95,
        "s_int": s_int,
        "s_int_aref": s_int_aref,
        "c_bar": c_bar,
        "s_ref_anomaly": 1.0 - a_ref,
        "s_ref_sint_anomaly": (1.0 - a_ref) * s_int,
        "s_ext_anomaly": 1.0 - a_ext,
        "consensus_area_px": int(consensus_mask.sum()),
    }


def compute_lower_mad(values: np.ndarray) -> Tuple[float, float]:
    """Unscaled Lower-Tail MAD for left-skewed bounded agreement metrics in [0, 1]."""
    finite_vals = np.asarray(values, dtype=np.float64)
    finite_vals = finite_vals[np.isfinite(finite_vals)]
    if finite_vals.size == 0:
        raise ValueError("Cannot compute Lower-Tail MAD on empty/all-nonfinite array.")
    med = float(np.median(finite_vals))
    lower_devs = med - finite_vals[finite_vals <= med]
    mad_minus = float(np.median(lower_devs)) if lower_devs.size > 0 else 0.0
    return med, mad_minus


def calibrate_single_aref_threshold(
    a_ref_clean: np.ndarray,
    a_dsc_clean: np.ndarray,
    a_nsd_clean: np.ndarray,
    s_int_clean: np.ndarray,
    c_bar_clean: np.ndarray,
    k: float = 3.0,
    fallback_quantile: float = 0.05,
) -> Dict[str, float]:
    """
    Distribution-free single-threshold calibration on `clean_cal`:
      `tau_ref(k) = Median(A_ref_cal) - k * MAD_-(A_ref_cal)`
    alongside descriptive reference summaries for `DSC`, `NSD`, `S_int`, and `c_bar`.
    """
    if k <= 0.0:
        raise ValueError(f"Expected k > 0, got k={k}")

    med_ref, mad_ref = compute_lower_mad(a_ref_clean)
    if mad_ref > 1e-12:
        tau_ref = float(np.clip(med_ref - k * mad_ref, 0.0, 1.0))
    else:
        tau_ref = float(np.quantile(a_ref_clean, fallback_quantile))

    med_dsc, mad_dsc = compute_lower_mad(a_dsc_clean)
    med_nsd, mad_nsd = compute_lower_mad(a_nsd_clean)
    med_int, mad_int = compute_lower_mad(s_int_clean)
    med_c, mad_c = compute_lower_mad(c_bar_clean)

    return {
        "k": float(k),
        "median_a_ref": med_ref,
        "mad_minus_a_ref": mad_ref,
        "tau_ref": tau_ref,
        "median_a_dsc": med_dsc,
        "mad_minus_a_dsc": mad_dsc,
        "median_a_nsd": med_nsd,
        "mad_minus_a_nsd": mad_nsd,
        "median_s_int": med_int,
        "mad_minus_s_int": mad_int,
        "median_c_bar": med_c,
        "mad_minus_c_bar": mad_c,
    }


def calibrate_internal_aref_threshold(
    s_int_aref_clean: np.ndarray,
    k_int: float = 2.0,
    fallback_quantile: float = 0.05,
) -> Dict[str, float]:
    """
    Distribution-free internal agreement calibration on `clean_cal` for Scenario D gating:
      `tau_int(k_int) = Median(S_int_Aref_cal) - k_int * MAD_-(S_int_Aref_cal)`.
    """
    if k_int <= 0.0:
        raise ValueError(f"Expected k_int > 0, got k_int={k_int}")
    vals = np.asarray(s_int_aref_clean, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    med_int, mad_int = compute_lower_mad(vals)
    if mad_int > 1e-12:
        tau_int = float(np.clip(med_int - k_int * mad_int, 0.0, 1.0))
    else:
        tau_int = float(np.quantile(vals, fallback_quantile))
    return {
        "k_int": float(k_int),
        "median_s_int_aref": med_int,
        "mad_minus_s_int_aref": mad_int,
        "tau_int": tau_int,
    }


def classify_binary_triage(
    a_ref: float,
    tau_ref: float,
    consensus_nonempty: bool = True,
) -> Tuple[int, str]:
    """
    Binary GT auditing decision rule:
      - `0` (`Clean GT`): `consensus_nonempty` AND `a_ref >= tau_ref`
      - `1` (`GT Error`): `a_ref < tau_ref` OR `not consensus_nonempty`
    """
    if consensus_nonempty and float(a_ref) >= float(tau_ref):
        return 0, BINARY_TRIAGE_NAMES[0]
    return 1, BINARY_TRIAGE_NAMES[1]
