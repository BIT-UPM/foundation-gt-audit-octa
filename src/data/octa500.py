"""
src/data/octa500.py
Portable OCTA-500 metadata loader reading `OCTA-500_3x3.xlsx` and `OCTA-500_6x6.xlsx`
directly from `--data-dir` and resolving native superficial `.bmp` images and `GT_FAZ` masks.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.metrics.faz_metrics import get_native_spacing_mm


def load_octa500_metadata(
    cfg: Dict[str, Any],
    tracks: Optional[List[str]] = None,
    verify_files: bool = True,
) -> pd.DataFrame:
    """
    Loads OCTA-500 subject metadata for the requested tracks (`3M`, `6M`) directly from
    `cfg["paths"]["data_dir"]` and attaches resolved `image_path` and `mask_path`.
    """
    data_dir = Path(cfg["paths"]["data_dir"])
    masks_subdir = str(cfg["dataset"].get("masks_subdir", "GT_FAZ"))
    target_tracks = tracks or list(cfg["dataset"]["tracks"].keys())

    records: List[Dict[str, Any]] = []
    for track_name in target_tracks:
        track_cfg = cfg["dataset"]["tracks"][track_name]
        meta_path = data_dir / track_cfg["meta_xlsx"]
        if not meta_path.exists():
            raise FileNotFoundError(
                f"OCTA-500 metadata workbook not found: {meta_path}. "
                f"Ensure OCTA-500 is placed under --data-dir ({data_dir})."
            )

        df_meta = pd.read_excel(meta_path)
        meta_by_id = {int(row["ID"]): row for _, row in df_meta.iterrows()}

        expected_ids = list(range(int(track_cfg["id_min"]), int(track_cfg["id_max"]) + 1))
        if sorted(meta_by_id.keys()) != expected_ids:
            raise ValueError(
                f"{track_name}: metadata IDs do not match expected range "
                f"{expected_ids[0]}..{expected_ids[-1]}"
            )

        expected_hw = tuple(track_cfg["native_size"])
        spacing_mm = get_native_spacing_mm(track_name, hw=expected_hw)
        strata_map = track_cfg["clinical_strata_map"]

        for sid in expected_ids:
            row = meta_by_id[sid]
            img_path = data_dir / track_cfg["image_subdir"] / f"{sid}.bmp"
            mask_path = data_dir / masks_subdir / f"{sid}.bmp"
            if verify_files and (not img_path.exists() or not mask_path.exists()):
                raise FileNotFoundError(
                    f"Missing OCTA-500 .bmp image or GT mask for subject {sid}: "
                    f"image={img_path}, mask={mask_path}"
                )

            disease = str(row["Disease"]).strip()
            clinical_stratum = str(strata_map[disease])

            records.append({
                "subject_id": sid,
                "track": track_name,
                "fov": str(track_cfg["fov_label"]),
                "sex": str(row.get("Sex", "")).strip(),
                "eye": str(row.get("OS/OD", "")).strip(),
                "age": int(row["Age"]) if "Age" in row and pd.notna(row["Age"]) else -1,
                "disease": disease,
                "clinical_stratum": clinical_stratum,
                "height_px": int(expected_hw[0]),
                "width_px": int(expected_hw[1]),
                "spacing_mm": float(spacing_mm[0]),
                "image_path": str(img_path),
                "mask_path": str(mask_path),
            })

    return pd.DataFrame(records).sort_values(["track", "subject_id"]).reset_index(drop=True)
