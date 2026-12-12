#!/usr/bin/env python3
"""
scripts/05_downstream_ablation.py
Downstream 7-stage 2D U-Net retraining ablation on untouched `clean_test`:
  - Scenario A (`A_raw`): Unaudited clean training pool (0% synthetic noise + unmodified natural tail).
  - Scenario B (`B_noisy`): Unaudited corrupted training pool (`10%, 20%, 30%`).
  - Scenario C (`C_audited_filtered`): Blindly audited and filtered (`A_ref < tau_ref(k)` discarded).
  - Scenario D (`D_repaired`): Blindly audited; flagged scans repaired with SAM consensus if
    `S_int^{A_ref} >= tau_int(k_int=2.0)`, otherwise discarded.

Modes:
  - `--mode locked_k` (default): Primary ablation at `k = 3.0` across `10%, 20%, 30%` +
    `20%` sensitivity sweep across `k in {2.0, 2.5, 3.0, 3.5, 4.0}` (`28` total runs across 3M & 6M).
  - `--mode optimal_k`: Per-track optimal threshold benchmark (`k* = 2.0` for 3M, `k* = 2.5` for 6M)
    reusing completed Scenario A/B runs when present.

Supports multi-GPU slot-aware parallel scheduling via `--devices cuda:0,cuda:1`.
"""

import argparse
import json
import logging
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import build_seg_dataloaders
from src.data.octa500 import load_octa500_metadata
from src.data.partitioner import load_split_manifest
from src.evaluation.remediation import build_clean_test_items, construct_condition_training_set
from src.evaluation.stats import (
    build_optimal_vs_locked_df,
    build_scenario_d_audit_df,
    compute_ablation_wilcoxon_table,
    summarize_technical_clean_test,
)
from src.metrics.faz_metrics import calibrate_internal_aref_threshold
from src.models.unet2d import build_criterion, build_unet2d
from src.training.optimizer import build_optimizer_and_scheduler
from src.training.predictor import NativeGridPredictor
from src.training.trainer import SegmentationTrainer
from src.utils.config import add_common_cli_args, load_project_config
from src.utils.helpers import resolve_device, set_determinism_all, setup_logger
from src.utils.tracking import OptionalTracker


CONDITION_DISPLAY = {
    "A_raw": "A. Raw Unaudited (0% Synth + Natural Tail)",
    "B_noisy": "B. Noisy Baseline (Unaudited)",
    "C_audited_filtered": "C. Audited + Filtered (Single tau_ref)",
    "D_repaired": "D. Audited + S_int-Gated Repair",
}


def build_locked_k_run_specs(cfg: Dict[str, Any], tracks: List[str]) -> List[Dict[str, Any]]:
    ab_cfg = cfg["downstream_ablation"]
    seed = int(ab_cfg["seed"])
    rates = [float(r) for r in ab_cfg["noise_rates"]]
    pk = float(ab_cfg["primary_k"])
    inc_d = bool(ab_cfg.get("include_scenario_d", True))
    k_int = float(ab_cfg.get("scenario_d_k_int", 2.0))
    sens_rate = float(ab_cfg["sensitivity_noise_rate"])
    sens_pct = int(round(sens_rate * 100))
    sens_ks = [float(k) for k in ab_cfg["sensitivity_k_grid"]]

    specs: List[Dict[str, Any]] = []
    for trk in sorted(tracks, key=lambda t: 0 if t == "6M" else 1):
        specs.append({
            "run_key": f"{trk}_A_raw_s{seed}",
            "track": trk,
            "condition": "A_raw",
            "noise_rate": 0.0,
            "noise_pct": 0,
            "k": 0.0,
            "k_int": 0.0,
            "threshold_source": "none",
            "is_primary_ablation": True,
            "is_sensitivity_sweep": False,
            "seed": seed,
        })
        for rate in sorted(rates):
            pct = int(round(rate * 100))
            specs.append({
                "run_key": f"{trk}_B_noisy_{pct}_s{seed}",
                "track": trk,
                "condition": "B_noisy",
                "noise_rate": rate,
                "noise_pct": pct,
                "k": 0.0,
                "k_int": 0.0,
                "threshold_source": "none",
                "is_primary_ablation": True,
                "is_sensitivity_sweep": False,
                "seed": seed,
            })
            specs.append({
                "run_key": f"{trk}_C_audited_filtered_{pct}_k_{pk:.1f}_s{seed}",
                "track": trk,
                "condition": "C_audited_filtered",
                "noise_rate": rate,
                "noise_pct": pct,
                "k": pk,
                "k_int": 0.0,
                "threshold_source": "locked",
                "is_primary_ablation": True,
                "is_sensitivity_sweep": (pct == sens_pct),
                "seed": seed,
            })
            if inc_d:
                specs.append({
                    "run_key": f"{trk}_D_repaired_{pct}_k_{pk:.1f}_kint_{k_int:.1f}_s{seed}",
                    "track": trk,
                    "condition": "D_repaired",
                    "noise_rate": rate,
                    "noise_pct": pct,
                    "k": pk,
                    "k_int": k_int,
                    "threshold_source": "locked",
                    "is_primary_ablation": True,
                    "is_sensitivity_sweep": False,
                    "seed": seed,
                })
        for kv in sens_ks:
            if abs(kv - pk) < 1e-6:
                continue
            specs.append({
                "run_key": f"{trk}_C_audited_filtered_{sens_pct}_k_{kv:.1f}_s{seed}",
                "track": trk,
                "condition": "C_audited_filtered",
                "noise_rate": sens_rate,
                "noise_pct": sens_pct,
                "k": kv,
                "k_int": 0.0,
                "threshold_source": f"k_{kv:.1f}",
                "is_primary_ablation": False,
                "is_sensitivity_sweep": True,
                "seed": seed,
            })
    return specs


def build_optimal_k_run_specs(cfg: Dict[str, Any], tracks: List[str]) -> List[Dict[str, Any]]:
    ab_cfg = cfg["downstream_ablation"]
    seed = int(ab_cfg["seed"])
    rates = [float(r) for r in ab_cfg["noise_rates"]]
    k_by_trk = {k: float(v) for k, v in ab_cfg["optimal_k_by_track"].items()}
    k_int = float(ab_cfg.get("scenario_d_k_int", 2.0))

    specs: List[Dict[str, Any]] = []
    for trk in sorted(tracks, key=lambda t: 0 if t == "6M" else 1):
        tk = float(k_by_trk[trk])
        specs.append({
            "run_key": f"{trk}_A_raw_s{seed}",
            "track": trk,
            "condition": "A_raw",
            "noise_rate": 0.0,
            "noise_pct": 0,
            "k": 0.0,
            "k_int": 0.0,
            "threshold_source": "none",
            "is_primary_ablation": True,
            "is_sensitivity_sweep": False,
            "seed": seed,
        })
        for rate in sorted(rates):
            pct = int(round(rate * 100))
            specs.append({
                "run_key": f"{trk}_B_noisy_{pct}_s{seed}",
                "track": trk,
                "condition": "B_noisy",
                "noise_rate": rate,
                "noise_pct": pct,
                "k": 0.0,
                "k_int": 0.0,
                "threshold_source": "none",
                "is_primary_ablation": True,
                "is_sensitivity_sweep": False,
                "seed": seed,
            })
            specs.append({
                "run_key": f"{trk}_C_audited_filtered_{pct}_k_{tk:.1f}_s{seed}",
                "track": trk,
                "condition": "C_audited_filtered",
                "noise_rate": rate,
                "noise_pct": pct,
                "k": tk,
                "k_int": 0.0,
                "threshold_source": f"k_{tk:.1f}",
                "is_primary_ablation": True,
                "is_sensitivity_sweep": False,
                "seed": seed,
            })
            specs.append({
                "run_key": f"{trk}_D_repaired_{pct}_k_{tk:.1f}_kint_{k_int:.1f}_s{seed}",
                "track": trk,
                "condition": "D_repaired",
                "noise_rate": rate,
                "noise_pct": pct,
                "k": tk,
                "k_int": k_int,
                "threshold_source": f"k_{tk:.1f}",
                "is_primary_ablation": True,
                "is_sensitivity_sweep": False,
                "seed": seed,
            })
    return specs


def _resolve_tau_int(cal_dir: Path, cal_payload: Dict[str, Any], track: str, k_int: float, cfg: Dict[str, Any]) -> float:
    int_th = cal_payload.get("internal_thresholds")
    if int_th and abs(float(int_th.get("k_int", -1.0)) - float(k_int)) < 1e-6:
        return float(int_th["tau_int"])
    cal_csv = cal_dir / f"clean_cal_metrics_{track}.csv"
    if not cal_csv.exists():
        raise FileNotFoundError(
            f"Missing clean_cal_metrics_{track}.csv under {cal_dir} needed to compute tau_int(k_int={k_int})."
        )
    df_cal = pd.read_csv(cal_csv)
    res = calibrate_internal_aref_threshold(
        s_int_aref_clean=df_cal["s_int_aref"].to_numpy(),
        k_int=float(k_int),
        fallback_quantile=float(cfg.get("calibration", {}).get("fallback_quantile", 0.05)),
    )
    return float(res["tau_int"])


def execute_single_unet_run(
    spec: Dict[str, Any],
    cfg: Dict[str, Any],
    device: torch.device,
    ablation_dir: Path,
) -> Dict[str, Any]:
    run_key = str(spec["run_key"])
    trk = str(spec["track"])
    cond = str(spec["condition"])
    pct = int(spec["noise_pct"])
    seed = int(spec["seed"])

    run_dir = ablation_dir / trk / "runs" / run_key
    result_json_path = run_dir / "run_result.json"
    preds_csv_path = run_dir / "clean_test_preds.csv"
    if result_json_path.exists() and preds_csv_path.exists():
        with open(result_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"ablation_{run_key}", log_file=str(run_dir / "run.log"))

    cal_dir = Path(cfg["paths"]["calibration_dir"])
    corr_dir = Path(cfg["paths"]["corruptions_dir"])
    flag_dir = Path(cfg["paths"]["flagging_dir"])
    primary_model = str(cfg["auditing"]["primary_model"])

    df_meta_trk = load_octa500_metadata(cfg, tracks=[trk], verify_files=True)
    sp = load_split_manifest(cfg, track=trk)

    cal_json = cal_dir / f"calibration_{trk}.json"
    if not cal_json.exists():
        raise FileNotFoundError(
            f"Calibration JSON not found: {cal_json}. Run `scripts/02_calibrate_auditor.py` first."
        )
    with open(cal_json, "r", encoding="utf-8") as f:
        cal_payload = json.load(f)

    ref_pct = pct if pct > 0 else 10
    df_manifest = pd.read_csv(corr_dir / f"corruption_manifest_{trk}_{ref_pct}.csv")

    auditor_scores_df: Optional[pd.DataFrame] = None
    tau_ref: Optional[float] = None
    tau_int: Optional[float] = None
    if cond in ("C_audited_filtered", "D_repaired"):
        scores_csv = flag_dir / f"scores_{primary_model}_{trk}_{pct}.csv"
        if not scores_csv.exists():
            raise FileNotFoundError(
                f"Auditor scores not found: {scores_csv}. Run `scripts/04_audit_flagging.py` first."
            )
        auditor_scores_df = pd.read_csv(scores_csv)
        t_src = str(spec["threshold_source"])
        tau_ref = float(
            cal_payload["thresholds"]["tau_ref"]
            if t_src == "locked"
            else cal_payload["sensitivity_thresholds"][t_src]["tau_ref"]
        )
    if cond == "D_repaired":
        k_int_val = float(spec.get("k_int", cfg["downstream_ablation"].get("scenario_d_k_int", 2.0)))
        tau_int = _resolve_tau_int(cal_dir, cal_payload, trk, k_int_val, cfg)

    train_items, filter_stats = construct_condition_training_set(
        condition=cond,
        track=trk,
        df_manifest_full=df_manifest,
        auditor_scores_df=auditor_scores_df,
        tau_ref=tau_ref,
        tau_int=tau_int,
    )
    test_items = build_clean_test_items(split_payload=sp, df_meta_track=df_meta_trk)

    eff_seed = seed + (300 if trk == "3M" else 600)
    set_determinism_all(eff_seed)

    train_loader, _ = build_seg_dataloaders(train_items=train_items, val_items=None, config=cfg, seed=eff_seed)
    _, test_loader = build_seg_dataloaders(
        train_items=train_items[:2],
        val_items=test_items,
        config={**cfg, "data": {**cfg["data"], "cache_rate": 0.0}},
        seed=eff_seed,
    )
    assert test_loader is not None

    model = build_unet2d(cfg)
    criterion = build_criterion(cfg)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    trainer = SegmentationTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=None,
        config=cfg,
        device=device,
        output_dir=str(run_dir),
        logger_name=f"tr_{run_key}",
        tracker=None,
        val_every_n_epochs=max(1, int(cfg["training"]["num_epochs"])),
    )
    fit_info = trainer.fit(save_best_checkpoint=False)
    ckpt_f = run_dir / "checkpoint_final.pth"
    if ckpt_f.exists():
        ckpt_f.unlink()

    predictor = NativeGridPredictor(
        model=trainer.raw_model,
        device=device,
        tta=bool(cfg.get("inference", {}).get("tta", True)),
        use_amp=bool(cfg["training"].get("amp", True)),
        amp_dtype_str=str(cfg["training"].get("amp_dtype", "bfloat16")),
    )
    df_preds_full = predictor.evaluate_loader(
        loader=test_loader,
        save_masks_dir=str(run_dir / "preds_masks"),
        save_probs_dir=None,
    )
    keep_cols = ["subject_id", "track", "fov", "disease", "clinical_stratum", "a_ref", "dsc", "nsd", "hd95_px", "hd95_mm"]
    df_preds = df_preds_full[[c for c in keep_cols if c in df_preds_full.columns]].sort_values("subject_id").reset_index(drop=True)
    df_preds.to_csv(preds_csv_path, index=False)

    summary_stats = summarize_technical_clean_test(df_preds)
    res_payload = {
        **spec,
        "condition_display": CONDITION_DISPLAY[cond],
        "n_pool": int(filter_stats["n_pool"]),
        "n_trained": int(len(train_items)),
        "n_dropped": int(filter_stats["n_dropped"]),
        "n_replaced": int(filter_stats.get("n_replaced", 0)),
        "tau_ref": round(float(tau_ref), 5) if tau_ref is not None else None,
        "tau_int": round(float(tau_int), 5) if tau_int is not None else None,
        "posthoc_audit_breakdown": filter_stats.get("posthoc_audit_breakdown", {}),
        "total_train_sec": round(float(fit_info["total_train_sec"]), 3),
        "final_train_loss": round(float(fit_info["final_train_loss"]), 6),
        "device_used": str(device),
        "preds_csv": str(preds_csv_path),
        "history_csv": str(run_dir / "training_history.csv"),
        "result_json": str(result_json_path),
        **summary_stats,
    }
    with open(result_json_path, "w", encoding="utf-8") as f:
        json.dump(res_payload, f, indent=2)

    logger.info(
        f"[{run_key}] A_ref={res_payload['a_ref_mean']:.4f} | DSC={res_payload['dsc_mean']:.4f} | "
        f"NSD={res_payload['nsd_mean']:.4f} | HD95={res_payload['hd95_mm_mean']:.4f}mm "
        f"(trained={res_payload['n_trained']}/{res_payload['n_pool']}, {res_payload['total_train_sec']:.1f}s)"
    )

    del trainer, predictor, model, criterion, optimizer, scheduler, train_loader, test_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res_payload


def dispatch_queue(
    specs: List[Dict[str, Any]],
    args: argparse.Namespace,
    device_slots: List[str],
    ablation_dir: Path,
    logger: logging.Logger,
    reuse_dirs: Optional[List[Path]] = None,
) -> List[Dict[str, Any]]:
    completed: Dict[str, Dict[str, Any]] = {}
    queue: List[Dict[str, Any]] = []
    search_dirs = [ablation_dir] + list(reuse_dirs or [])

    for sp in specs:
        found = False
        for s_dir in search_dirs:
            rj = s_dir / str(sp["track"]) / "runs" / str(sp["run_key"]) / "run_result.json"
            pc = s_dir / str(sp["track"]) / "runs" / str(sp["run_key"]) / "clean_test_preds.csv"
            if rj.exists() and pc.exists():
                with open(rj, "r", encoding="utf-8") as f:
                    res_d = json.load(f)
                res_d["is_primary_ablation"] = bool(sp["is_primary_ablation"])
                res_d["is_sensitivity_sweep"] = bool(sp["is_sensitivity_sweep"])
                completed[str(sp["run_key"])] = res_d
                logger.info(f"[REUSE] {sp['run_key']} already completed on disk.")
                found = True
                break
        if not found:
            queue.append(sp)

    total_to_run = len(queue)
    done_now = 0
    active: Dict[int, Dict[str, Any]] = {}
    try:
        while queue or active:
            for slot_idx in list(active.keys()):
                info = active[slot_idx]
                ret = info["proc"].poll()
                if ret is not None:
                    info["log_fh"].close()
                    sp = info["spec"]
                    dev_s = info["dev"]
                    del active[slot_idx]
                    if ret != 0:
                        raise RuntimeError(f"Worker failed (exit={ret}) for {sp['run_key']} on {dev_s}")
                    rj = ablation_dir / str(sp["track"]) / "runs" / str(sp["run_key"]) / "run_result.json"
                    with open(rj, "r", encoding="utf-8") as f:
                        res_d = json.load(f)
                    completed[str(sp["run_key"])] = res_d
                    done_now += 1
                    logger.info(
                        f"[QUEUE {done_now}/{total_to_run}] Finished {sp['run_key']} on {dev_s} -> "
                        f"A_ref={res_d['a_ref_mean']:.4f}, DSC={res_d['dsc_mean']:.4f}, NSD={res_d['nsd_mean']:.4f}"
                    )

            for slot_idx, dev_s in enumerate(device_slots):
                if not queue or slot_idx in active:
                    continue
                sp = queue.pop(0)
                run_dir = ablation_dir / str(sp["track"]) / "runs" / str(sp["run_key"])
                run_dir.mkdir(parents=True, exist_ok=True)
                fh = open(run_dir / "worker_stdout.log", "w", encoding="utf-8")
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--config", str(args.config),
                    "--single-run-json", json.dumps(sp),
                    "--device", dev_s,
                    "--ablation-dir-override", str(ablation_dir),
                ]
                if args.data_dir:
                    cmd.extend(["--data-dir", str(args.data_dir)])
                if args.output_dir:
                    cmd.extend(["--output-dir", str(args.output_dir)])
                if args.manifests_dir:
                    cmd.extend(["--manifests-dir", str(args.manifests_dir)])
                proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
                active[slot_idx] = {"proc": proc, "spec": sp, "log_fh": fh, "dev": dev_s}
                logger.info(f"[DISPATCH slot={slot_idx} -> {dev_s}] {sp['run_key']} ({len(queue)} remaining)")
                time.sleep(1.5)

            if active:
                time.sleep(2.0)
    finally:
        for info in active.values():
            try:
                info["proc"].terminate()
                info["log_fh"].close()
            except Exception:
                pass

    return [completed[str(sp["run_key"])] for sp in specs]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Downstream 2D U-Net retraining ablation across Scenarios A, B, C, and D."
    )
    add_common_cli_args(parser)
    parser.add_argument(
        "--mode",
        type=str,
        default="locked_k",
        choices=["locked_k", "optimal_k"],
        help="Run locked k=3.0 (+ 20%% k-sweep) or per-track optimal k* (2.0 for 3M, 2.5 for 6M).",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default="cuda:0",
        help="Comma-separated PyTorch device slots for parallel dispatch (e.g. cuda:0,cuda:1).",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Single-worker device.")
    parser.add_argument("--single-run-json", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--ablation-dir-override", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    cfg = load_project_config(
        config_path=args.config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        manifests_dir=args.manifests_dir,
        enable_mlflow=args.mlflow,
        include_unet_config=True,
    )

    if args.single_run_json is not None:
        spec = json.loads(args.single_run_json)
        device = resolve_device(args.device)
        ab_dir = Path(args.ablation_dir_override or cfg["paths"]["ablation_dir"])
        execute_single_unet_run(spec=spec, cfg=cfg, device=device, ablation_dir=ab_dir)
        return

    tracks = ["3M", "6M"] if args.track == "all" else [args.track]
    ab_cfg = cfg["downstream_ablation"]
    seed = int(ab_cfg["seed"])
    is_opt_mode = (args.mode == "optimal_k")
    primary_k = float(ab_cfg["primary_k"])
    opt_k_by_trk = {k: float(v) for k, v in ab_cfg["optimal_k_by_track"].items()}
    k_by_trk = {t: (opt_k_by_trk[t] if is_opt_mode else primary_k) for t in tracks}
    k_int = float(ab_cfg.get("scenario_d_k_int", 2.0))
    noise_pcts = [int(round(float(r) * 100)) for r in ab_cfg["noise_rates"]]

    locked_dir = Path(cfg["paths"]["ablation_dir"])
    out_dir = Path(cfg["paths"]["optimal_k_dir"]) if is_opt_mode else locked_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"ablation_{args.mode}", log_file=str(out_dir / f"ablation_{args.mode}.log"))

    specs = build_optimal_k_run_specs(cfg, tracks) if is_opt_mode else build_locked_k_run_specs(cfg, tracks)
    device_slots = [s.strip() for s in args.devices.split(",") if s.strip()]
    reuse_dirs = [locked_dir] if is_opt_mode else None

    if len(device_slots) == 1:
        device = resolve_device(device_slots[0], logger=logger)
        run_rows = []
        for sp in specs:
            reused = None
            for s_dir in ([out_dir] + list(reuse_dirs or [])):
                rj = s_dir / str(sp["track"]) / "runs" / str(sp["run_key"]) / "run_result.json"
                pc = s_dir / str(sp["track"]) / "runs" / str(sp["run_key"]) / "clean_test_preds.csv"
                if rj.exists() and pc.exists():
                    with open(rj, "r", encoding="utf-8") as f:
                        reused = json.load(f)
                    reused["is_primary_ablation"] = bool(sp["is_primary_ablation"])
                    reused["is_sensitivity_sweep"] = bool(sp["is_sensitivity_sweep"])
                    break
            run_rows.append(reused if reused is not None else execute_single_unet_run(sp, cfg, device, out_dir))
    else:
        run_rows = dispatch_queue(
            specs=specs,
            args=args,
            device_slots=device_slots,
            ablation_dir=out_dir,
            logger=logger,
            reuse_dirs=reuse_dirs,
        )

    preds_by_key = {str(r["run_key"]): pd.read_csv(str(r["preds_csv"])) for r in run_rows}
    df_runs = pd.DataFrame(run_rows)
    df_wilcoxon = compute_ablation_wilcoxon_table(
        preds_by_key=preds_by_key,
        tracks=tracks,
        seed=seed,
        noise_pcts=noise_pcts,
        primary_k=primary_k,
        scenario_d_k_int=k_int,
        primary_k_by_track=k_by_trk,
    )
    df_d_audit = build_scenario_d_audit_df(run_rows)

    runs_csv = out_dir / "ablation_summary.csv"
    wilc_csv = out_dir / "ablation_wilcoxon.csv"
    audit_csv = out_dir / "scenario_d_posthoc_audit.csv"
    df_runs.to_csv(runs_csv, index=False)
    df_wilcoxon.to_csv(wilc_csv, index=False)
    if len(df_d_audit):
        df_d_audit.to_csv(audit_csv, index=False)

    opt_vs_locked_csv = out_dir / "optimal_k_vs_locked_k3.csv"
    if is_opt_mode:
        df_ovl = build_optimal_vs_locked_df(
            preds_by_key=preds_by_key,
            locked_ablation_dir=locked_dir,
            tracks=tracks,
            seed=seed,
            k_by_trk=opt_k_by_trk,
            locked_k=primary_k,
            noise_pcts=noise_pcts,
            k_int=k_int,
        )
        if len(df_ovl):
            df_ovl.to_csv(opt_vs_locked_csv, index=False)

    logger.info(f"Completed {len(run_rows)} runs ({args.mode}) -> saved tables under {out_dir}")

    tracker = OptionalTracker(cfg)
    with tracker.start_run(f"05_Downstream_Ablation_{args.mode}"):
        tracker.set_tags({"stage": "downstream_ablation", "mode": args.mode, "tracks": ",".join(tracks)})
        tracker.log_artifact(str(runs_csv), artifact_path="tables")
        tracker.log_artifact(str(wilc_csv), artifact_path="tables")
        if audit_csv.exists():
            tracker.log_artifact(str(audit_csv), artifact_path="tables")
        if opt_vs_locked_csv.exists():
            tracker.log_artifact(str(opt_vs_locked_csv), artifact_path="tables")


if __name__ == "__main__":
    main()
