"""Run an actual local Airflow DagRun and persist task states from its metadata DB."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(
    AIRFLOW_HOME=str(ROOT / "runtime/airflow"),
    AIRFLOW__CORE__LOAD_EXAMPLES="False",
    AIRFLOW__CORE__DAGS_FOLDER=str(ROOT / "dags"),
)
from dags.retrain import dag, folder


def main():
    run = dag.test()
    path = folder(run.run_id)
    states = {t.task_id: t.state for t in run.get_task_instances()}
    ordered = {t.task_id: states[t.task_id] for t in dag.topological_sort()}
    print("Airflow", run.run_id, run.state)
    for k, v in ordered.items():
        print(f"{k:24} {v}")
    if run.state != "success":
        raise SystemExit(1)
    drift = json.loads((path / "drift.json").read_text())
    assert (states["train"] == "success") == drift["retrain"]
    state = {"run_id": run.run_id, "state": run.state, "tasks": ordered, "drift": drift}
    (path / "dag.json").write_text(json.dumps(state, indent=2) + "\n")
    kind = "drift" if drift["retrain"] else "control"
    (ROOT / "runtime" / f"{kind}.json").write_text(json.dumps(state, indent=2) + "\n")
    print("KS", drift["ks"], "limit", drift["limit"], "retrain", drift["retrain"])


if __name__ == "__main__":
    main()
