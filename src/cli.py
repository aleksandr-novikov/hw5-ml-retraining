"""Noninteractive task entry points for the Airflow workers."""

import argparse
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = "false"


def run(task):
    if task in ("prepare", "monitor"):
        from . import data

        getattr(data, task)()
    elif task in ("bootstrap", "train", "stage"):
        from . import training

        getattr(training, task)()
    elif task == "replay":
        from .replay import replay

        replay()
    elif task == "decide":
        from .analysis import decide

        decide()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task", choices=["prepare", "monitor", "bootstrap", "train", "stage", "replay", "decide"]
    )
    run(parser.parse_args().task)
