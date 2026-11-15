"""MLflow experiment tracking.

Each strategy run logs its parameters, metrics and artifacts (per-question results,
chunk statistics, sample chunks) to a local MLflow store in the project root
(`mlflow.db` + `mlartifacts/`). Browse with:  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import mlflow

from third_umpire.config import PROJECT_ROOT

TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"


def start_experiment(name: str) -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(PROJECT_ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(name)
