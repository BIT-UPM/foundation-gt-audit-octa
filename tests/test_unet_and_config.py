"""Unit tests for portable configuration loading, optional tracking, and 2D U-Net + loss."""

from pathlib import Path

import torch

from src.models.unet2d import build_criterion, build_unet2d
from src.utils.config import load_project_config
from src.utils.tracking import OptionalTracker


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_portable_config_and_cli_overrides(tmp_path):
    cfg = load_project_config(
        config_path=str(REPO_ROOT / "configs" / "default.yaml"),
        data_dir=str(tmp_path / "my_octa"),
        output_dir=str(tmp_path / "my_out"),
        include_unet_config=True,
    )
    assert cfg["paths"]["data_dir"] == str(tmp_path / "my_octa")
    assert cfg["paths"]["output_dir"] == str(tmp_path / "my_out")
    assert cfg["mlflow"]["enabled"] is False
    assert cfg["network"]["n_stages"] == 7
    assert cfg["corruptions"]["target_aref_band"] == [0.65, 0.80]
    assert cfg["downstream_ablation"]["optimal_k_by_track"] == {"3M": 2.0, "6M": 2.5}

    # OptionalTracker is a clean no-op when disabled
    tracker = OptionalTracker(cfg)
    assert tracker.enabled is False
    with tracker.start_run("noop"):
        tracker.set_tags({"k": "v"})
        tracker.log_params({"a": 1})
        tracker.log_metrics({"m": 0.5})


def test_unet2d_forward_backward_and_deep_supervision():
    cfg = load_project_config(str(REPO_ROOT / "configs" / "default.yaml"), include_unet_config=True)
    # Lightweight channel width for fast CPU unit testing while preserving 7-stage topology
    cfg["network"]["features_per_stage"] = [8, 8, 16, 16, 32, 32, 32]

    model = build_unet2d(cfg)
    criterion = build_criterion(cfg)

    x = torch.randn(2, 1, 128, 128)
    y = torch.randint(0, 2, (2, 128, 128))
    y[:, :8, :8] = 255  # verify ignore_index=255 masking

    model.train()
    outputs = model(x)
    assert isinstance(outputs, list)
    assert len(outputs) == 6
    assert outputs[0].shape == (2, 2, 128, 128)

    loss = criterion(outputs, y)
    assert torch.isfinite(loss)
    loss.backward()

    model.eval()
    with torch.inference_mode():
        eval_out = model(x)
    assert isinstance(eval_out, torch.Tensor)
    assert eval_out.shape == (2, 2, 128, 128)
