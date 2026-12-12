"""
src/utils/tracking.py
Lightweight optional MLflow tracking wrapper.
Disabled by default so all scripts run completely self-contained without requiring MLflow.
"""

from contextlib import contextmanager
import os
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


def flatten_dict(d: Dict[str, Any], parent_key: str = "", sep: str = ".") -> Dict[str, Any]:
    """Flattens a nested dict into dot-separated scalar entries suitable for parameter logging."""
    items: Dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        elif isinstance(v, (list, tuple)):
            items[new_key] = str(v)
        else:
            items[new_key] = v
    return items


class OptionalTracker:
    """No-op experiment tracker that forwards to MLflow only when `enabled=True`."""

    def __init__(self, cfg: Dict[str, Any], enabled: Optional[bool] = None):
        ml_cfg = cfg.get("mlflow", {})
        self.enabled = bool(ml_cfg.get("enabled", False)) if enabled is None else bool(enabled)
        self._mlflow = None

        if self.enabled:
            os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
            try:
                import mlflow
            except ImportError as exc:
                raise ImportError(
                    "MLflow tracking was requested (--mlflow), but `mlflow` is not installed. "
                    "Install it with `pip install mlflow` or run without `--mlflow`."
                ) from exc

            out_dir = Path(cfg["paths"]["output_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            tracking_uri = str(ml_cfg.get("tracking_uri", f"sqlite:///{out_dir / 'mlflow.db'}"))
            artifact_loc = ml_cfg.get("artifact_location") or str(out_dir / "mlruns_artifacts")
            exp_name = str(ml_cfg.get("experiment_name", "Foundation_GT_Audit"))

            Path(artifact_loc).mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri(tracking_uri)
            existing = mlflow.get_experiment_by_name(exp_name)
            if existing is None:
                mlflow.create_experiment(name=exp_name, artifact_location=artifact_loc)
            mlflow.set_experiment(exp_name)
            self._mlflow = mlflow

    @contextmanager
    def start_run(self, run_name: str, nested: bool = False) -> Iterator[None]:
        if not self.enabled or self._mlflow is None:
            yield
            return
        with self._mlflow.start_run(run_name=run_name, nested=nested):
            yield

    def set_tags(self, tags: Dict[str, Any]) -> None:
        if self.enabled and self._mlflow is not None:
            self._mlflow.set_tags({k: str(v) for k, v in tags.items()})

    def log_params(self, params: Dict[str, Any]) -> None:
        if self.enabled and self._mlflow is not None:
            safe = {k: str(v)[:250] for k, v in params.items()}
            self._mlflow.log_params(safe)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        if self.enabled and self._mlflow is not None:
            clean = {k: float(v) for k, v in metrics.items() if v == v and abs(float(v)) != float("inf")}
            if clean:
                self._mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: str, artifact_path: Optional[str] = None) -> None:
        if self.enabled and self._mlflow is not None and os.path.exists(path):
            self._mlflow.log_artifact(path, artifact_path=artifact_path)
