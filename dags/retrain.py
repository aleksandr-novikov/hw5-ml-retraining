"""One scheduling environment, one ML interpreter. No model imports at DAG parse time."""

import json
import os
import subprocess
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.sensors.base import PokeReturnValue
from airflow.sensors.python import PythonSensor

ROOT = Path(__file__).resolve().parents[1]


def folder(run_id):
    return ROOT / "runtime/runs" / sha256(run_id.encode()).hexdigest()[:16]


def execute_step(step, run_id, **_):
    env = {**os.environ, "HW5_RUN": run_id}
    subprocess.run(
        [str(ROOT / ".venv/bin/python"), "-m", "src.cli", step],
        cwd=ROOT,
        env=env,
        check=True,
        timeout=900,
    )


def sense(run_id, **_):
    location = folder(run_id)
    if not (location / "dataset.json").is_file():
        return False
    execute_step("monitor", run_id)
    drift = json.loads((location / "drift.json").read_text())
    # No drift is a successful observation; do not time out waiting for an incident.
    return PokeReturnValue(is_done=True, xcom_value=drift)


def exceeds_limit(ti, **_):
    result = ti.xcom_pull(task_ids="drift_sensor")
    return result["ks"] > result["limit"]


def valid(run_id, **_):
    return json.loads((folder(run_id) / "selection.json").read_text())["passed"]


with DAG(
    "credit_retraining",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    dagrun_timeout=timedelta(minutes=40),
) as dag:

    def task(name):
        return PythonOperator(task_id=name, python_callable=execute_step, op_kwargs={"step": name})

    sensor = PythonSensor(
        task_id="drift_sensor", python_callable=sense, poke_interval=5, timeout=120
    )
    drift_gate = ShortCircuitOperator(task_id="drift_above_limit", python_callable=exceeds_limit)
    quality_gate = ShortCircuitOperator(task_id="validation_passed", python_callable=valid)
    (
        task("prepare")
        >> task("bootstrap")
        >> sensor
        >> drift_gate
        >> task("train")
        >> quality_gate
        >> task("stage")
        >> task("replay")
        >> task("decide")
    )
