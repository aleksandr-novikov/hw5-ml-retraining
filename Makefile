PY := .venv/bin/python
AF := .airflow/bin
export AIRFLOW_HOME := $(CURDIR)/runtime/airflow
export AIRFLOW__CORE__DAGS_FOLDER := $(CURDIR)/dags
export AIRFLOW__CORE__LOAD_EXAMPLES := False
export AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION := True
export AIRFLOW__CORE__EXECUTOR := SequentialExecutor
export AIRFLOW__CORE__DAG_DISCOVERY_SAFE_MODE := True
export AIRFLOW__CORE__DEFAULT_TIMEZONE := utc
export AIRFLOW__LOGGING__LOGGING_LEVEL := WARNING

.PHONY: install db control demo test report serve share ui
install:
	uv venv --python 3.11 --allow-existing .venv
	uv pip sync --python $(PY) requirements.txt
	uv venv --python 3.11 --allow-existing .airflow
	uv pip sync --python $(AF)/python airflow.txt
	$(MAKE) db

db:
	$(AF)/airflow db migrate

control:
	AGE_SHIFT=0 $(AF)/python scripts/run_dag.py

demo:
	$(AF)/python scripts/run_dag.py

test:
	$(PY) -m pytest -q
	$(AF)/python -m unittest discover -s dags -p 'check_*.py'

report:
	$(PY) -m src.report

serve:
	$(PY) app.py

share:
	$(PY) app.py --share $(B)

ui:
	$(PY) -m mlflow ui --host 127.0.0.1 --port 5050 --backend-store-uri 'sqlite:///$(CURDIR)/runtime/mlflow.db'

.PHONY: verify sample
verify:
	$(PY) -m src.inspect_run

sample:
	$(PY) scripts/sample.py
