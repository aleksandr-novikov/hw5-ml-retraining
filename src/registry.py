"""Registry operations. Only local artifacts created by the experiment are loaded."""

import mlflow
from mlflow.tracking import MlflowClient

from .config import EXPERIMENT, HOME, KEY, NAME, ROOT, URI


def connect():
    HOME.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(URI)
    mlflow.set_registry_uri(URI)
    client = MlflowClient()
    if client.get_experiment_by_name(EXPERIMENT) is None:
        client.create_experiment(EXPERIMENT, artifact_location=(HOME / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return client


def active(client, stage):
    found = [v for v in client.search_model_versions(f"name='{NAME}'") if v.current_stage == stage]
    if len(found) > 1:
        raise RuntimeError(f"Multiple versions in {stage}")
    return found[0] if found else None


def move(client, version, stage):
    return client.transition_model_version_stage(
        NAME, str(version), stage, archive_existing_versions=True
    )


def register(client, model, stage, run_name, params, metrics, artifact=None):
    with mlflow.start_run(run_name=run_name, tags={"batch": KEY}) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if artifact:
            mlflow.log_artifact(str(artifact))
        # Pin the complete preprocessing environment without running dependency inference.
        mlflow.sklearn.log_model(model, "pipeline", pip_requirements=str(ROOT / "requirements.txt"))
        version = mlflow.register_model(f"runs:/{run.info.run_id}/pipeline", NAME)
        return move(client, version.version, stage)


def load(version):
    return mlflow.sklearn.load_model(f"models:/{NAME}/{version}")
